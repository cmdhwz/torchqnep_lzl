import pytest
import torch

from torchnep_qnep.train import _solve_b1
from test_training_fixes import Store, Model


def test_b1_refreshes_model_and_honors_masks():
    class Current(Model):
        def compute_properties_qnep(self, *args, **kwargs):
            assert not kwargs["need_forces"] and not kwargs["need_virial"]
            assert not torch.is_grad_enabled()
            return {"Etot": torch.tensor([self.energy, 999.])}

    model = Current()
    for energy in (2., -7.):
        model.energy = energy
        assert _solve_b1(model, Store()) == energy
        assert _solve_b1(model, Store(), return_sums=True) == (2 * energy, 2.)


def test_validation_cache_bound_and_index_order():
    from torchnep_qnep.data import ValidationBatches
    store = Store()
    store.collate = lambda ids: {"ids": torch.tensor(ids, dtype=torch.int32)}
    cache = ValidationBatches(store, 8)
    first = cache([0, 1])
    assert cache([0, 1]) is first
    second = cache([1, 0])
    assert second["ids"].tolist() == [1, 0]
    assert cache([1, 0]) is not second


@pytest.mark.parametrize("sizes", [
    [[0, 0, 0], [0, 0, 0]],
    [[0, 1, 128], [129, 0, 256], [128, 128, 1]],
    [[257, 127, 129], [0, 0, 1]],
])
def test_angular_tiles_skip_empty_and_keep_order(sizes):
    from torchnep_qnep.fast import _angular_tiles
    tile_count = max(map(sum, sizes)) // 128 + len(sizes[0])
    expected = torch.zeros(len(sizes), tile_count, 2, dtype=torch.int32)
    for i, row in enumerate(sizes):
        offset = tile = 0
        for size in row:
            for start in range(0, size, 128):
                expected[i, tile, 0] = offset + start
                expected[i, tile, 1] = min(size - start, 128)
                tile += 1
            offset += size
    assert torch.equal(_angular_tiles(torch.tensor(sizes), tile_count), expected)


def test_fixed_response_plan_requires_identical_pool_counts():
    from torchnep_qnep.ion_loss import _fixed_response
    counts = torch.tensor([[1., 0, 3, 0], [1., 0, 3, 0], [0., 2, 0, 1]])
    assert _fixed_response(counts, [2, 1], None) is not None
    assert _fixed_response(counts, [1, 2], None) is None


@pytest.mark.parametrize("mode", [0, 2, 3])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_response_validation_uses_current_weights(tmp_path, mode):
    from test_group_response import case
    from torchnep_qnep.data import QNEPDataStore, read_qnep_xyz, training_structures
    from torchnep_qnep.ion_loss import validation_response
    from torchnep_qnep.model import QNEPModel
    from torchnep_qnep.train import parse_qnep_in

    _, spec = case(tmp_path)
    cfg = parse_qnep_in(tmp_path / "nep.in")
    cfg["charge_mode"] = mode
    frames = read_qnep_xyz(str(tmp_path / "train.xyz"))
    store = QNEPDataStore(training_structures(frames, cfg, "compact"),
                          torch.device("cuda"), torch.float32, cfg)
    torch.manual_seed(42)
    model = QNEPModel(cfg).cuda().float()
    spec.update(channels=["sr_oh"], detail_radii={"Cl-H": 2.8})
    args = tmp_path / "ion.json", spec, cfg, model, store, "auto", "compact"
    fast = validation_response(*args, use_cuda=True)
    slow = validation_response(*args)
    for size in (2, 2, 1):
        current = fast.validation_metrics(size)
        reference = slow.validation_metrics(size)
        assert fast.validation_geometry is not None
        assert current["response_counts"] == reference["response_counts"]
        for x, y in zip(current["response_rmse"], reference["response_rmse"]):
            if y is None:
                assert x is None
            else:
                assert x == pytest.approx(y, rel=5e-4, abs=2e-5)
        with torch.no_grad():
            for net in model.fitting_nets:
                net.w1.mul_(0.5)
    batch = store.collate([0])
    def energy():
        return model.compute_properties_qnep(
            batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
            batch["batch_koff"], need_forces=False, need_virial=False)["Etot"]
    with torch.inference_mode():
        fast_energy = energy()
    batch.pop("_ewald_layout", None)
    torch.testing.assert_close(fast_energy, energy(), rtol=1e-5, atol=1e-6)
