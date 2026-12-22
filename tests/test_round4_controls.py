import json

import pytest
import torch
from test_init_training import _inputs, _train
from torchnep_qnep import load_qnep_txt
from torchnep_qnep.accuracy import load_config


@pytest.mark.parametrize("options", [
    {"gradient_budget": 0.01}, {"gradient_batches": 1, "gradient_budget": True},
    {"gradient_batches": 1, "gradient_mode": "selected"},
    {"gradient_batches": 1, "gradient_on_restart": 1},
    {"ema": {"decay": 1}}, {"ema": {"decay": .8, "interval": 0}},
    {"ema": {"decay": .5, "unknown": True}},
])
def test_invalid_controls(options, tmp_path):
    path = tmp_path / "options.json"
    path.write_text(json.dumps(options))
    with pytest.raises(ValueError):
        load_config(path)


def test_controls(tmp_path):
    cfg, data = _inputs(tmp_path)
    valid = tmp_path / "valid.xyz"
    valid.write_text(data.read_text().replace("5.4", "5.3"))
    spec = dict(ema={"decay": .75}, gradient_batches=1, gradient_mode="basic",
                gradient_budget=1e-10, gradient_interval=1, gradient_on_restart=False,
                balanced=dict(tolerances={"rmse_f": .03}), score_weights={"rmse_e": 1})
    path = tmp_path / "options.json"
    path.write_text(json.dumps(spec))
    def run(name, n, restart=False):
        folder = tmp_path / name
        m = _train(cfg, data, folder, num_epochs=n, valid_file=valid,
                   accuracy_config=path, restart=restart)
        assert m["best_balanced_epoch"] and (folder / "nep_best_balanced.txt").is_file()
        assert m["ema_updates"] == n and "rmse_f" in m["ema_validation"]
        assert len(list(folder.glob("gradient_probe_*.json"))) == 1
        return torch.load(folder / "checkpoint.pt", weights_only=False)
    one = run("split", 1)
    two = run("split", 2, True)
    full = run("full", 2)
    h = json.loads((tmp_path / "full/history.json").read_text())
    assert h[-1]["gradient_diagnostic"]["skipped"] == "budget"
    for key, v in full["ema"]["params"].items():
        torch.testing.assert_close(v, one["model"][key].lerp(full["model"][key], .25))
        torch.testing.assert_close(v, two["ema"]["params"][key], rtol=0, atol=0)
    load_qnep_txt(tmp_path / "full/nep_ema.txt")
    spec["ema"]["decay"] = .5
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="ema"):
        run("split", 3, True)


def test_limits_and_interval(tmp_path):
    cfg, data = _inputs(tmp_path)
    valid = tmp_path / "valid.xyz"
    valid.write_text(data.read_text().replace("5.4", "5.3"))
    path = tmp_path / "options.json"
    path.write_text(json.dumps(dict(ema=dict(decay=.6, start=2, interval=2),
        balanced=dict(tolerances={"rmse_f": .03}, limits={"rmse_f": 1e-15}))))
    out = tmp_path / "out"
    m = _train(cfg, data, out, num_epochs=3, valid_file=valid, accuracy_config=path)
    assert m["ema_updates"] == 1
    assert m["best_balanced_epoch"] is None and not (out / "nep_best_balanced.txt").exists()


def test_old_outputs_and_off(tmp_path):
    cfg, data = _inputs(tmp_path)
    valid = tmp_path / "valid.xyz"
    valid.write_text(data.read_text().replace("5.4", "5.3"))
    path = tmp_path / "options.json"
    spec = dict(ema=dict(decay=.5, start=5), gradient_mode="off", gradient_batches=1,
                balanced=dict(tolerances={"rmse_f": .03}, limits={"rmse_f": 1e-15}))
    path.write_text(json.dumps(spec))
    out = tmp_path / "out"
    out.mkdir()
    names = ("nep_ema.txt", "nep_best_balanced.txt")
    for name in names:
        (out / name).write_text("old")
    _train(cfg, data, out, num_epochs=1, valid_file=valid, accuracy_config=path)
    for name in names:
        assert not (out / name).exists()
        assert next(out.glob("previous-*/" + name)).read_text() == "old"
    assert not (out / "gradient_probe.json").exists()


def test_unobserved_force(tmp_path, monkeypatch):
    from test_probe_modes import PairStore, probe
    collate = PairStore.collate
    monkeypatch.setattr(PairStore, "collate", lambda self, ids: dict(collate(self, ids), has_f=False))
    r = probe(mode="selected", terms=["force_H"])
    assert r["force_H"]["norm"] == 0 and r["force_H"]["multiplier"] is None


def test_response_groups():
    from torchnep_qnep.ion_loss import response_groups
    values = [0.1, None, 0.2, None] * 4
    report = response_groups(dict(response_rmse=values, response_counts=[2, 0, 1, 0]*4,
                                  slope=values, response_relative=values), {"sr", "lr_ii"})
    assert set(report) == {"sr_oh", "lr_ii"}
    assert report["sr_oh"]["Na-O"]["atoms"] == 2
    assert report["lr_ii"]["Na-Cl"]["rmse"] is None
    assert report["lr_ii"]["Cl-Na"]["relative"] == .2


def test_zero_weight_stage():
    from types import SimpleNamespace
    from test_probe_modes import probe
    physics = SimpleNamespace(step=0, pes=SimpleNamespace(rng=None, sample_counts={}, config={}, coefficients={}),
                              directed=SimpleNamespace(lambdas={"d3": 0.}), _fused_losses=lambda: ({}, {}))
    terms = probe(physics=physics, mode="selected", terms=["directed_d3"])
    assert terms["directed_d3"]["norm"] == 0


def test_explicit_transition_during_restart(tmp_path):
    cfg, data = _inputs(tmp_path)
    path = tmp_path / "options.json"
    path.write_text(json.dumps(dict(gradient_batches=1, gradient_on_restart=False,
        gradient_on_transition=True, stages=[dict(after=1, lr=.001)])))
    out = tmp_path / "out"
    _train(cfg, data, out, num_epochs=1, accuracy_config=path)
    _train(cfg, data, out, restart=True, num_epochs=2, accuracy_config=path)
    assert json.loads((out / "gradient_probe_2.json").read_text())["reason"] == "transition"
