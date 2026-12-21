import math

import pytest
import torch

from torchnep_qnep.train import _evaluate, _split_indices, _restart_signature
from torchnep_qnep.ddp import _val_sums


class Store:
    dtype = torch.float32
    device = torch.device("cpu")
    has_forces = True
    has_virial = True
    natoms = [1, 1]

    def collate(self, indices):
        assert indices == [0, 1]
        return dict(natoms=torch.tensor([1, 1]), weight=torch.tensor([2., 3.]),
                    energy=torch.tensor([0., 0.]), energy_mask=torch.tensor([1, 0]),
                    forces=torch.zeros(2, 3), force_mask=torch.tensor([0, 1]),
                    virial=torch.zeros(2, 9), virial_mask=torch.tensor([1, 0]),
                    atom_types=torch.tensor([0, 0]), struct_idx=torch.tensor([0, 1]),
                    num_structures=2, charge=torch.zeros(2), N=2,
                    ktab=None, ktab_off=None, batch_kidx=None, batch_koff=None)


class Model(torch.nn.Module):
    def compute_properties_qnep(self, *args, **kwargs):
        return dict(Etot=torch.tensor([2., 9.]), forces=torch.ones(2, 3),
                    virial=torch.ones(2, 9), q=torch.zeros(2))


def test_validation_masks_and_weights():
    lambdas = dict(lambda_e=1., lambda_f=1., lambda_v=1., lambda_q=0.)
    m = _evaluate(Model(), Store(), 2, [0, 1], {}, lambdas)
    assert m["rmse_e"] == pytest.approx(math.sqrt(8))
    assert m["rmse_f"] == pytest.approx(math.sqrt(3))
    assert m["rmse_v"] == pytest.approx(math.sqrt(2))
    assert m["loss"] == pytest.approx(13)
    d = _val_sums(Model(), Store(), 2, {}, lambdas)
    assert d["se"] == pytest.approx(8)
    assert d["sf"] == pytest.approx(3)
    assert d["sv"] == pytest.approx(2)


def test_split_bounds_and_restart_identity():
    for n, ratio in [(0, 0), (1, .5), (3, 1), (3, -.1)]:
        with pytest.raises(ValueError):
            _split_indices(n, ratio, 1)
    train, valid = _split_indices(2, .99, 1)
    assert len(train) == len(valid) == 1
    cfg = {"type_names": ["Si", "O"], "charge_mode": 0}
    original = _restart_signature(8, .25, None, cfg)
    assert original != _restart_signature(8, .5, None, cfg)
    assert original != _restart_signature(8, .25, None, dict(cfg, type_names=["O", "Si"]))


def test_stage2_restart_preserves_boundary(tmp_path):
    from torchnep_qnep import train_qnep
    from test_nep import INPUT
    config = tmp_path / "nep.in"
    data = tmp_path / "data.xyz"
    data.write_text("".join(
        f'4\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3:forces:R:3 '
        f'energy={-8 + i / 10} pbc="T T T"\n'
        f'Si 4 4 4 0 0 0\nO {5.4 + i / 50} 4 4 1 0 0\n'
        'O 4 5.4 4 -1 0 0\nSi 5 5 5 0 0 0\n' for i in range(8)))
    config.write_text(INPUT.replace("stage2 0", "stage2 1") + "lambda_v 0\n")
    out = tmp_path / "out"
    train_qnep(config, data, output_dir=out, valid_ratio=.25, run_seed=123, device="cpu", accelerator="eager")
    first = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert first["stage"] == 2
    config.write_text(config.read_text().replace("epoch 2", "epoch 3"))
    train_qnep(config, data, output_dir=out, valid_ratio=.25, restart=True, device="cpu", accelerator="eager")
    resumed = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert resumed["stage"] == 2
    assert resumed["start2"] == first["start2"]
    assert resumed["epoch"] == 3
