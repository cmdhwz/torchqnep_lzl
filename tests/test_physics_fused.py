import pytest
import torch

from torchnep_qnep.physics import Physics


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_auxiliary_graph_energy_and_force_gradients():
    from types import SimpleNamespace
    model = torch.nn.Linear(1, 1, bias=False, device="cuda")
    class Geometry:
        device = torch.device("cuda")
        def forward(self, ids, virial=False, parameters=None):
            weight = model.weight if parameters is None else parameters[model.weight]
            value = (ids.float() + 1) * weight.reshape(())
            return {"Etot": value, "forces": value[:, None, None] ** 2}
    physics = Physics.__new__(Physics)
    physics.geometry = Geometry()
    physics.geometry_indices = {i: i for i in range(10)}
    physics.geometry_graph = None
    physics.geometry_graph_attempted = False
    physics.pes = SimpleNamespace(model=model, stores={"train": SimpleNamespace(natoms=[1] * 10)})
    for count, use_force in ((2, False), (3, True), (9, True)):
        refs = [("train", i) for i in range(count)]
        model.zero_grad(set_to_none=True)
        energies, forces = physics._predict_fused(refs, refs if use_force else [])
        loss = sum(x.square().sum() for x in energies.values())
        if use_force:
            loss = loss + sum(x.square().sum() for x in forces.values())
        loss.backward()
        actual = model.weight.grad.clone()
        model.zero_grad(set_to_none=True)
        value = torch.arange(1, count + 1, device="cuda") * model.weight.reshape(())
        (value.square().sum() + (value.pow(4).sum() if use_force else 0)).backward()
        torch.testing.assert_close(actual, model.weight.grad)
    assert physics.geometry_graph is not None and physics.geometry_graph[0] == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_dynamic_native_geometry_matches_cached(tmp_path):
    import numpy as np
    from torchnep_qnep import QNEPModel, parse_qnep_in
    from torchnep_qnep.data import read_qnep_xyz, training_structures, QNEPDataStore
    from torchnep_qnep.fast import Geometry, batch_runner

    config = tmp_path / "nep.in"
    config.write_text("type 1 H\nmodel nep\nzbl off\ncutoff 3 3\nn_max 2 2\nbasis_size 2 2\nl_max 4 0 0\nneuron 4\n")
    xyz = tmp_path / "data.xyz"
    xyz.write_text("".join(
        '2\nLattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3:forces:R:3 energy=-1 pbc="T T T"\n'
        f'H 0 0 0 0 0 0\nH {distance} 0 0 0 0 0\n'
        for distance in (1.2, 1.4)))
    cfg = parse_qnep_in(config)
    structs = training_structures(read_qnep_xyz(xyz), cfg, "compact")
    store = QNEPDataStore(structs, torch.device("cuda"), torch.float32, cfg, neighbor_mode="compact")
    model = QNEPModel(cfg).cuda()
    cache = Geometry(model, store)
    indices = np.array([1, 0])
    batch = store.collate(indices.tolist())
    dynamic = cache.for_batch(store, indices, batch)
    standalone = batch_runner(model, store, 2).for_batch(store, indices, batch)
    ids = torch.arange(2, dtype=torch.int32, device="cuda")
    ref_ids = torch.tensor(indices, dtype=torch.int32, device="cuda")
    results = []
    for geometry, selected in ((dynamic, ids), (cache, ref_ids), (standalone, ids)):
        model.zero_grad(set_to_none=True)
        out = geometry.forward(selected, virial=True)
        (out["Etot"].square().sum() + out["forces"].square().sum()
         + out["v_sys"].square().sum()).backward()
        results.append(([out[k].detach().clone() for k in ("Etot", "forces", "v_sys")],
                        [p.grad.clone() if p.grad is not None else None for p in model.parameters()]))
    for candidate in results[1:]:
        for left, right in zip(results[0][0], candidate[0]):
            torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-5)
        for left, right in zip(results[0][1], candidate[1]):
            assert (left is None) == (right is None)
            if left is not None:
                torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-4)
    store.natoms[0] = 3
    assert cache.for_batch(store, indices, batch) is None
    with pytest.raises(ValueError, match="fixed-size"):
        batch_runner(model, store, 2)


class FakePES:
    coefficients = {"ang": .3, "coop": .4, "proj": .5}
    def __init__(self, x):
        self.x, self.calls = x, []
    def draw_selection(self):
        return {"ang": [0], "coop": [0], "proj": [0]}
    def selection_refs(self, selected):
        return [("train", 0), ("train", 1)]
    def _refs(self, group):
        return [("train", 0), ("train", 1), ("train", 1), ("train", 2)]
    def _predict_needed(self, refs, force_refs, batch_size=None):
        refs = list(dict.fromkeys(refs))
        force_refs = list(dict.fromkeys(force_refs))
        self.calls.append((refs, force_refs, batch_size))
        return ({r: self.x * (r[1] + 1) for r in refs + force_refs},
                {r: self.x.square() * (r[1] + 1) for r in force_refs})
    def losses_from_predictions(self, selected, e, f):
        return {"ang": e["train", 0].square(), "coop": e["train", 1].square(),
                "proj": f["train", 2].square()}
    def sample_losses(self):
        selected = self.draw_selection()
        e, f = self._predict_needed(self.selection_refs(selected), self._refs(0)[2:])
        return self.losses_from_predictions(selected, e, f)


class FakeDirected:
    total_steps = 10
    lambdas = {k: .1 * (i + 1) for i, k in enumerate(("d3", "axial", "collective", "fc", "angular", "thermal"))}
    def __init__(self, pes):
        self.pes = pes
    def select(self, step):
        return {"d3": 1}, [("train", 0), ("train", 2)]
    def prediction_plan(self, selected, refs):
        return [([2], True), ([0], False)]
    def predict(self, plan):
        return self.pes._predict_needed([("train", 0), ("train", 2)], [("train", 2)])
    def evaluate(self, selected, e, f):
        z = e["train", 0] + f["train", 2]
        return {k: (i + 1) * z.square() for i, k in enumerate(self.lambdas)}, {}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_fused_predictions_match_losses_and_gradients(device):
    results = []
    for fused in (False, True):
        x = torch.tensor(0.7, dtype=torch.float64, device=device, requires_grad=True)
        physics = Physics.__new__(Physics)
        physics.config, physics.fused, physics.step = {"eval_batch_size": 4}, fused, 3
        physics.pes = FakePES(x)
        physics.directed = FakeDirected(physics.pes)
        physics.backward(x.square())
        results.append((x.grad.clone(), {k: v.clone() for k, v in physics.pending.items()}, physics.pes.calls))
    torch.testing.assert_close(results[0][0], results[1][0])
    assert results[0][1].keys() == results[1][1].keys()
    for key in results[0][1]:
        torch.testing.assert_close(results[0][1][key], results[1][1][key])
    assert len(results[0][2]) == 2 and len(results[1][2]) == 1
    refs, forces, batch_size = results[1][2][0]
    assert len(refs) == len(set(refs)) and len(forces) == len(set(forces))
    assert batch_size is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_cached_fp64_model_matches_reference(tmp_path, device):
    from torchnep_qnep import QNEPModel, parse_qnep_in
    from torchnep_qnep.data import read_qnep_xyz, training_structures, QNEPDataStore
    config = tmp_path / "nep.in"
    config.write_text("type 1 H\nmodel nep\ncutoff 3 3\nn_max 2 2\nbasis_size 2 2\nl_max 4 0 0\nneuron 4\n")
    xyz = tmp_path / "data.xyz"
    xyz.write_text('2\nLattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3:forces:R:3 energy=-1 pbc="T T T"\nH 0 0 0 0 0 0\nH 1.2 0 0 0 0 0\n')
    cfg = parse_qnep_in(config)
    frames = training_structures(read_qnep_xyz(xyz), cfg, "compact")
    store = QNEPDataStore(frames, torch.device(device), torch.float64, cfg, neighbor_mode="compact")
    batch = store.collate([0])
    model = QNEPModel(cfg).to(device=device, dtype=torch.float64)
    results = []
    for use_cache in (False, True):
        model.physics_cached_derivatives = use_cache
        model.zero_grad(set_to_none=True)
        out = model.compute_properties_qnep(batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"], batch["batch_koff"], need_forces=True, need_virial=True, backend="mulsum")
        (out["Etot"].square().sum() + out["forces"].square().sum() + out["virial"].square().sum()).backward()
        results.append(([out[k].detach().clone() for k in ("Etot", "forces", "virial")], [p.grad.clone() if p.grad is not None else None for p in model.parameters()]))
    for left, right in zip(results[0][0], results[1][0]):
        torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-10)
    for left, right in zip(results[0][1], results[1][1]):
        assert (left is None) == (right is None)
        if left is not None:
            torch.testing.assert_close(left, right, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("num_types", [1, 2, 3])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("with_derivative", [False, True])
def test_grouped_pair_values_and_gradients(device, num_types, empty, with_derivative):
    from torchnep_qnep.model import _grouped_pair
    torch.manual_seed(8)
    atom_types = torch.tensor([0, num_types - 1, 0], device=device, dtype=torch.int32)
    pi = torch.tensor([] if empty else [0, 1, 2, 0], device=device, dtype=torch.long)
    pj = torch.tensor([] if empty else [1, 0, 1, 2], device=device, dtype=torch.long)
    inputs = [torch.randn(len(pi), 4, dtype=torch.float64, device=device, requires_grad=True),
              torch.randn(num_types, num_types, 3, 4, dtype=torch.float64, device=device, requires_grad=True),
              torch.randn(len(pi), 4, dtype=torch.float64, device=device, requires_grad=True)]
    basis, coeff, derivative = inputs
    got = _grouped_pair(basis, pi, pj, atom_types, coeff, derivative if with_derivative else None)
    selected = coeff[atom_types[pi].long(), atom_types[pj].long()]
    expected = torch.einsum("pk,pnk->pn", basis, selected)
    if with_derivative:
        expected = (expected, torch.einsum("pk,pnk->pn", derivative, selected))
    got = got if with_derivative else (got,)
    expected = expected if with_derivative else (expected,)
    for actual, reference in zip(got, expected):
        torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)
    used = inputs if with_derivative else inputs[:2]
    actual_grad = torch.autograd.grad(sum(x.square().sum() for x in got), used)
    expected_grad = torch.autograd.grad(sum(x.square().sum() for x in expected), used)
    for actual, reference in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, reference, rtol=1e-11, atol=1e-11)
