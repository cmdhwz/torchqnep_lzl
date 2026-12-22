from unittest.mock import patch

import numpy as np
import pytest
import torch

from test_gradient_probe import Model, Store
from torchnep_qnep.gradient_probe import probe_gradients


class TwoBatches(Store):
    def collate(self, ids):
        b = super().collate(ids)
        # dE = [-8, 4], dF = [4, 4], dQ = [0, 0].
        b["energy"].fill_(6 if ids[0] == 0 else 0)
        b["charge"].fill_(2)
        return b


def probe(**kwargs):
    return probe_gradients(Model(), TwoBatches(), np.arange(2), 1, "torch",
        dict(lambda_e=1., lambda_f=1., lambda_v=0., lambda_q=1.),
        None, None, None, 2, {}, **kwargs)


def test_conflict_cosines_reuse_gradients():
    with patch("torch.autograd.grad", wraps=torch.autograd.grad) as grad:
        original = probe()
        calls = grad.call_count
        grad.reset_mock()
        report = probe(conflicts=True)
        assert grad.call_count == calls
    assert "conflicts" not in original
    assert report["terms"] == original["terms"]
    pairs = {(p["a"], p["b"]): p["cosine"] for p in report["conflicts"]}
    assert len(pairs) == len(report["conflicts"]) == 6
    assert pairs["E", "F"] == pytest.approx(-1 / np.sqrt(10))
    assert pairs["E", "force_H"] == pytest.approx(pairs["E", "F"])
    assert pairs["F", "force_H"] == pytest.approx(1.)
    for pair in [("E", "Q"), ("F", "Q"), ("Q", "force_H")]:
        assert pairs[pair] is None


def test_selected_pairs():
    report = probe(conflicts=True, mode="selected", terms=["force_H", "E"])
    assert report["conflicts"] == [
        {"a": "E", "b": "force_H", "cosine": pytest.approx(-1 / np.sqrt(10))}]
    assert probe(conflicts=True, mode="selected", terms=["native"])["conflicts"] == []


def test_auxiliary_pairs_and_absent_labels():
    class Ions:
        weights = {"ion": 1., "shell": 0.}
        iso = None
        step = 0

        def terms(self, ci, b, out):
            self.pending = {}
            return {"ion": -out["forces"].sum(), "shell": out["forces"].sum()}

        def _total(self, *args):
            pass

    report = probe_gradients(Model(), Store(), np.arange(1), 1, "torch",
        dict(lambda_e=0., lambda_f=1., lambda_v=1., lambda_q=0.),
        None, None, Ions(), 1, {}, mode="physics", conflicts=True)
    assert report["conflicts"] == [{"a": "F", "b": "ion", "cosine": -1.}]
