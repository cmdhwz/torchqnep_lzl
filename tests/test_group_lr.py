import json
import numpy as np
import pytest
import torch

from test_init_training import _inputs, _train
from torchnep_qnep.train import _make_optimizer, _stage_plan, _schedule_lr

SCALES = dict(radial=0.25, angular=0.5, output=0.75)


def checkpt(folder):
    return torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)


def test_stage_restart_and_diagnostics(tmp_path):
    cfg, data = _inputs(tmp_path)
    plan = dict(lr_multipliers=SCALES, residual_top_k=2,
                gradient_batches=1, gradient_interval=3, gradient_bounds=[.5, 2.],
                gradient_targets={"F": 1000.},
                stages=[dict(after=1, lr=.0005, lambda_f=2., keep_moments=True),
                        dict(after=3, lr=.0001, lambda_e=2., keep_moments=True)])
    options = tmp_path / "schedule.json"
    options.write_text(json.dumps(plan))
    full, split = tmp_path / "full", tmp_path / "split"
    _train(cfg, data, full, num_epochs=5, accuracy_config=options)
    _train(cfg, data, split, num_epochs=3, accuracy_config=options)
    _train(cfg, data, split, num_epochs=5, restart=True, accuracy_config=options)
    assert [row["epoch"] for row in json.loads((split / "history.json").read_text())] == [1, 2, 3, 4, 5]
    a, b = checkpt(full), checkpt(split)
    assert a["stage"] == b["stage"] == 3
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    assert {v["step"].item() for v in a["optimizer"]["state"].values()} == {5}
    h = json.loads((full / "history.json").read_text())
    assert [row["stage"] for row in h] == [1, 2, 2, 3, 3]
    assert h[-1]["loss_weights"]["lambda_f"] == 2.
    assert h[-1]["learning_rates"]["radial"] == pytest.approx(.000025)
    for i in (1, 2, 4):
        r = json.loads((full / f"gradient_probe_{i}.json").read_text())
        assert r["terms"]["F"]["bounded_multiplier"] == 2.
    assert len(json.loads((full / "residual_train.json").read_text())["hardest_force"]) == 2
    options.write_text(json.dumps(dict(plan, lr_multipliers={})))
    with pytest.raises(ValueError, match="lr_multipliers"):
        _train(cfg, data, split, restart=True, num_epochs=6, accuracy_config=options)


@pytest.mark.parametrize("keep", [True, False])
def test_legacy_keep(tmp_path, keep):
    cfg, data = _inputs(tmp_path)
    options = tmp_path / "options.json"
    options.write_text(json.dumps(dict(stage2_keep_moments=keep, lr_multipliers=SCALES)))
    dest = tmp_path / "out"
    _train(cfg, data, dest, num_epochs=3, stage2=True, start_stage2=1, accuracy_config=options)
    assert {v["step"].item() for v in checkpt(dest)["optimizer"]["state"].values()} == {3 if keep else 2}


@pytest.mark.parametrize("spec", [None, [], [{"after": 0, "lr": .1}],
    [{"after": 1, "lr": float("nan")}], [{"after": 1, "lr": .1, "lambda_e": -1}],
    [{"after": 1, "lr": .1, "keep_moments": 1}], [{"after": 1, "lr": .1}] * 2])
def test_invalid_plan(spec):
    with pytest.raises(ValueError):
        _stage_plan({"stages": spec}, {"charge_mode": 0}, {"lambda_q": 0.}, {}, 3)


def test_group_floor():
    opt = _make_optimizer([("c_param_2", torch.nn.Parameter(torch.ones(2)))], .001, 0, SCALES)
    _schedule_lr(opt, {}, 1, 0, 0, 1, 1, .1, .0005)
    assert opt.param_groups[0]["lr"] == pytest.approx(.000125)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", [0, 2])
def test_grouped_packed_adam(mode):
    from test_fast_training import config, frames
    from torchnep_qnep.fast import prepare, StepGraph
    from torchnep_qnep.model import QNEPModel
    from torchnep_qnep.data import QNEPDataStore, training_structures
    torch.manual_seed(4)
    cfg = config(mode)
    store = QNEPDataStore(training_structures(frames(), cfg, "compact"),
                          torch.device("cuda"), torch.float32, cfg)
    model = QNEPModel(cfg).cuda().float()
    cache, _ = prepare(model, store, None, 4)
    named = [(n, p) for n,p in model.named_parameters() if p.requires_grad and p is not model.b1]
    opt = _make_optimizer(named, .001, .01, SCALES)
    copies = [(n, p.detach().clone().requires_grad_()) for n,p in named]
    ref = _make_optimizer(copies, .001, .01, SCALES)
    g = StepGraph(cache, 4, dict(lambda_e=1., lambda_f=1., lambda_v=.1, lambda_q=.1),
                  None, 0., optim=opt)
    assert g.accumulate and len(opt.param_groups) == 4
    for i in range(2):
        for optimizer in (opt, ref):
            for group in optimizer.param_groups:
                group["lr"] *= .6
        _, bad = g.epoch([np.asarray([0, 1, 2, 3])], opt)
        assert not bad
        for (_, p), (_, q) in zip(named, copies):
            q.grad = p.grad.clone()
        ref.step()
        for (_, p), (_, q) in zip(named, copies):
            torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)
            for k in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(opt.state[p][k], ref.state[q][k])

def test_failed_checkpoint_preserves_prior_file(tmp_path, monkeypatch):
    from torchnep_qnep.train import _save_checkpoint
    from types import SimpleNamespace
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"prior")
    def broken_save(payload, path):
        with open(path, "wb") as f:
            f.write(b"partial")
        raise OSError("interrupted")
    monkeypatch.setattr(torch, "save", broken_save)
    model = SimpleNamespace(state_dict=dict, zbl=None, q_scaler=torch.ones(1))
    with pytest.raises(OSError, match="interrupted"):
        _save_checkpoint(checkpoint, model, None, 2, 42)
    assert checkpoint.read_bytes() == b"prior"


def test_grouped_cosine_and_stage_boundaries(tmp_path):
    cfg, data = _inputs(tmp_path)
    options = tmp_path / "options.json"
    options.write_text(json.dumps(dict(lr_multipliers=SCALES, cosine_warmup=0,
        stages=[dict(after=2, lr=.0004, keep_moments=True)])))
    out = tmp_path / "out"
    _train(cfg, data, out, num_epochs=4, accuracy_config=options, stop_lr=.00001)
    history = json.loads((out / "history.json").read_text())
    assert [row["lr"] for row in history] == pytest.approx([.001, .00001, .0004, .00001])
    for row in history:
        assert row["learning_rates"]["radial"] == pytest.approx(row["lr"]*.25)
