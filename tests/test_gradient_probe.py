import numpy as np
import pytest
import torch
from torchnep_qnep.gradient_probe import probe_gradients


class Model(torch.nn.Module):
    type_names = ["H"]
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(2.0))
    def compute_properties_qnep(self, batch, *args, **kwargs):
        return {"Etot": self.w.reshape(1), "q": self.w.reshape(1),
                "forces": self.w.expand(1, 3)}


class Store:
    has_forces = True
    has_virial = False
    def collate(self, ids):
        return dict(ktab=None, ktab_off=None, batch_kidx=None, batch_koff=None,
                    energy=torch.tensor([0.]), natoms=torch.tensor([1]), weight=torch.tensor([1.]),
                    has_e=True, energy_mask=torch.tensor([True]), has_f=True,
                    force_mask=torch.tensor([True]), forces=torch.zeros(1, 3),
                    atom_types=torch.tensor([0]), struct_idx=torch.tensor([0]),
                    has_v=False, num_structures=1, charge=torch.tensor([0.]))


def test_known_gradient_and_state():
    model = Model()
    model.w.grad = torch.tensor(7.)
    result = probe_gradients(model, Store(), np.array([0]), 1, "torch",
        dict(lambda_e=1., lambda_f=1., lambda_v=1., lambda_q=1.),
        None, None, None, 1, {"E": 0.5})
    terms = result["terms"]
    assert terms["E"]["norm"] == pytest.approx(4.)
    assert terms["F"]["norm"] == pytest.approx(4.)
    assert terms["force_H"]["norm"] == pytest.approx(4.)
    assert terms["native"]["norm"] == pytest.approx(12.)
    assert terms["E"]["multiplier"] == pytest.approx(1.5)
    assert model.w.item() == 2. and model.w.grad.item() == 7.


def test_invalid_target():
    with pytest.raises(ValueError, match="unknown target"):
        probe_gradients(Model(), Store(), np.array([0]), 1, "torch",
            dict(lambda_e=1., lambda_f=1., lambda_v=1., lambda_q=1.),
            None, None, None, 1, {"missing": 1.})


def test_real_nep_cpu(tmp_path):
    from torchnep_qnep import parse_qnep_in
    from torchnep_qnep.data import QNEPDataStore, read_qnep_xyz, training_structures
    from torchnep_qnep.model import QNEPModel
    inp = tmp_path / "nep.in"
    inp.write_text("type 1 H\nmodel nep\ncutoff 3 3\nn_max 1 1\nbasis_size 2 2\nl_max 4 0 0\nneuron 4\n")
    cfg = parse_qnep_in(str(inp))
    xyz = tmp_path / "train.xyz"
    xyz.write_text('2\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3 energy=0 pbc="T T T"\nH 0 0 0 0 0 0\nH 1 0 0 0 0 0\n')
    frames = read_qnep_xyz(str(xyz))
    store = QNEPDataStore(training_structures(frames, cfg, "compact"), torch.device("cpu"), torch.float32, cfg)
    model = QNEPModel(cfg).float()
    before = [p.detach().clone() for p in model.parameters()]
    result = probe_gradients(model, store, np.array([0]), 1, "auto",
        dict(lambda_e=1., lambda_f=1., lambda_v=1., lambda_q=0.),
        None, None, None, 1, {})
    assert result["terms"]["native"]["norm"] > 0
    assert all(torch.equal(p, old) and p.grad is None for p, old in zip(model.parameters(), before))


def test_alignment_and_zero_across_batches():
    class OpposedStore(Store):
        def collate(self, ids):
            b = super().collate(ids)
            b["energy"] = torch.tensor([4. if ids[0] == 0 else 0.])
            return b
    model = Model()
    model.w.grad = torch.tensor(7.)
    terms = probe_gradients(model, OpposedStore(), np.array([0, 1]), 1, "torch",
        dict(lambda_e=1., lambda_f=1., lambda_v=0., lambda_q=0.),
        None, None, None, 2, {})["terms"]
    assert terms["E"]["cosine"] == pytest.approx(2 ** -0.5)
    assert terms["F"]["cosine"] == pytest.approx(2 ** -0.5)
    assert terms["Q"]["cosine"] is None
    assert terms["native"]["cosine"] == pytest.approx(1.)
    assert model.w.grad.item() == 7.
    opposed = probe_gradients(model, OpposedStore(), np.array([0]), 1, "torch",
        dict(lambda_e=2., lambda_f=1., lambda_v=0., lambda_q=0.),
        None, None, None, 1, {})["terms"]
    assert opposed["F"]["cosine"] == pytest.approx(-1.)
    assert opposed["E"]["cosine"] == pytest.approx(1.)
