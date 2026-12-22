import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from test_gradient_probe import Model, Store
from torchnep_qnep.gradient_probe import probe_gradients


class PairModel(Model):
    type_names = ["H", "O"]

    def __init__(self):
        super().__init__()
        self.v = torch.nn.Parameter(torch.tensor(-1.))

    def compute_properties_qnep(self, batch, *args, **kwargs):
        return dict(Etot=(self.w + self.v).reshape(1), q=torch.stack((self.w, self.v)),
                    forces=torch.stack((self.w + self.v, self.w - self.v))[:, None].expand(-1, 3),
                    virial=self.v.expand(2, 9))


class PairStore(Store):
    has_virial = True

    def collate(self, ids):
        b = super().collate(ids)
        b.update(natoms=torch.tensor([2]), atom_types=torch.tensor([0, 1]),
                 struct_idx=torch.tensor([0, 0]), force_mask=torch.tensor([True, True]),
                 forces=torch.zeros(2, 3), has_v=True, virial_mask=torch.tensor([True]),
                 virial=torch.zeros(1, 9))
        return b


def probe(physics=None, ion=None, targets=None, **kwargs):
    return probe_gradients(PairModel(), PairStore(), np.array([0]), 1, "torch",
        dict(lambda_e=1., lambda_f=1., lambda_v=1., lambda_q=1.),
        torch.tensor([2., .5]), physics, ion, 1, targets, **kwargs)["terms"]


def test_gradient_reuse_and_native_reference():
    with patch("torch.autograd.grad", wraps=torch.autograd.grad) as grad:
        basic = probe(object(), object(), mode="basic")
        assert grad.call_count == 4
        assert set(basic) == {"native", "E", "F", "V", "Q"}
        grad.reset_mock()
        full = probe()
        assert grad.call_count == 5
        assert set(full) == set(basic) | {"force_H", "force_O"}
        assert full["F"]["norm"] == pytest.approx(np.hypot(4.75, 3.25))
        for key in basic:
            assert full[key] == pytest.approx(basic[key])
        for terms, calls in [(["force_H"], 2), (["V", "F"], 3), (["force_H", "force_O"], 3),
                             (["native"], 1), (["force_H", "force_O", "F"], 3)]:
            grad.reset_mock()
            selected = probe(object(), object(), mode="selected", terms=terms)
            assert grad.call_count == calls
            assert set(selected) == set(terms) | {"native"}
            for key in selected:
                assert selected[key] == pytest.approx(full[key])


def test_physics_omits_elements_and_isolates_state():
    class Ions:
        weights = {"ion": 1., "iso": 2.}
        iso = object()
        step = 4

        def terms(self, ci, b, out):
            self.pending = {}
            return {"ion": out["forces"].sum()}

        def _total(self, values, *args):
            if self.iso is not None:
                values["iso"] = -values["ion"]

    ion = Ions()
    physics = probe(ion=ion, mode="physics")
    assert set(physics) == {"native", "E", "F", "V", "Q", "ion", "iso"}
    selected = probe(object(), ion, mode="selected", terms=["ion"])
    assert set(selected) == {"ion", "native"}
    assert selected["ion"] == pytest.approx(physics["ion"])
    assert ion.step == 4 and ion.iso is not None and not hasattr(ion, "pending")


def test_selected_pes_and_directed_isolation():
    from torchnep_qnep.pes_loss import PESLoss

    class PES:
        config = dict(alpha_ang=1, alpha_coop=0, alpha_proj=0)
        rng = random.Random(42)
        sample_counts = {}
        coefficients = {"ang": 1.}
        draw_selection = PESLoss.draw_selection

        def _draw(self, term):
            self.sample_counts[term] = self.rng.random()
            return term

    class Physics:
        step = 7
        pes = PES()
        directed = SimpleNamespace(lambdas={"d3": 1.})

        def _fused_losses(self):
            use_pes = bool(self.pes.draw_selection()["ang"])
            use_directed = self.directed is not None
            assert use_pes != use_directed
            zero = torch.tensor(0.)
            return ({"ang": zero} if use_pes else {}, {"d3": zero} if use_directed else {})

    physics = Physics()
    state = physics.pes.rng.getstate()
    for term in ("pes_ang", "directed_d3"):
        measured = probe(physics, object(), mode="selected", terms=[term])
        assert set(measured) == {"native", term}
    assert physics.step == 7 and physics.directed is not None
    assert physics.pes.config["alpha_ang"] == 1 and not physics.pes.sample_counts
    assert physics.pes.rng.getstate() == state


@pytest.mark.parametrize("mode,terms", [
    ("bad", None), ("full", ["E"]), ("selected", None), ("selected", []),
    ("selected", ["E", "E"]), ("selected", "E"), ("selected", [" "]),
    ("selected", [1]), ("selected", ["missing"]), ("selected", ["iso"]),
])
def test_invalid_selection(mode, terms):
    with pytest.raises(ValueError, match="gradient_mode|gradient_terms"):
        probe(mode=mode, terms=terms)


def test_no_unmeasured_target():
    with pytest.raises(ValueError, match="unknown target"):
        probe(mode="basic", targets={"force_H": 1.})
