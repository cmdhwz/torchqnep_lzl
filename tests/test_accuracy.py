import json
import numpy as np
import pytest

from torchnep_qnep.accuracy import load_config, prepare_groups, training_order, cosine_lr, weighted_score


def test_configuration(tmp_path):
    p = tmp_path / "accuracy.json"
    p.write_text(json.dumps({"gradient_batches": 2, "score_weights": {"rmse_e": 1}}))
    assert load_config(p)["gradient_batches"] == 2
    p.write_text(json.dumps({"gradient_targets": {}}))
    with pytest.raises(ValueError):
        load_config(p)
    p.write_text(json.dumps({"score_weights": {"rmse_e": float("nan")}}))
    with pytest.raises(ValueError):
        load_config(p)


def test_order():
    groups = ["a"] * 7 + ["b"] * 3
    bins = prepare_groups(10, groups)
    a = training_order(np.random.default_rng(7), 10, bins)
    b = training_order(np.random.default_rng(7), 10, bins)
    assert np.array_equal(a, b)
    assert sorted(a) == list(range(10))
    assert np.array_equal(training_order(np.random.default_rng(9), 10), np.random.default_rng(9).permutation(10))
    with pytest.raises(ValueError):
        prepare_groups(9, groups)


def test_schedule_and_score():
    assert cosine_lr(0, 5, 2, 1., .1) == .5
    assert cosine_lr(1, 5, 2, 1., .1) == 1.
    assert cosine_lr(4, 5, 2, 1., .1) == .1
    assert weighted_score({"rmse_e": 2., "pes_proj": 3.}, {"rmse_e": 2., "pes_proj": 4.}) == 20.
    with pytest.raises(ValueError):
        weighted_score({"rmse_q": 1.}, {})


def test_accuracy_train_restart(tmp_path):
    import torch
    from test_init_training import _inputs, _train
    cfg, data = _inputs(tmp_path)
    valid = tmp_path / "valid.xyz"
    valid.write_text(data.read_text().replace("5.4", "5.3"))
    cfg.write_text(cfg.read_text().replace("epoch 1", "epoch 3"))
    options = tmp_path / "accuracy.json"
    options.write_text(json.dumps(dict(groups=[1, 1, 2, 2], cosine_warmup=1,
        gradient_batches=1, score_weights={"rmse_f": 1.})))
    out = tmp_path / "out"
    args = dict(accuracy_config=options, valid_file=valid)
    _train(cfg, data, out, **args)
    history = json.loads((out / "history.json").read_text())
    assert (out / "gradient_probe.json").is_file()
    assert (out / "nep_best_physics.txt").is_file()
    assert history[-1]["lr"] < history[0]["lr"]
    score = min(row["physics_score"] for row in history)
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["selection"]["best"] == score
    cfg.write_text(cfg.read_text().replace("epoch 3", "epoch 4"))
    result = _train(cfg, data, out, restart=True, **args)
    assert result["best_physics_score"] <= score


def test_anchor_and_response_score():
    from torchnep_qnep.accuracy import validation_score
    from types import SimpleNamespace
    def selected(split, terms):
        assert split == "valid" and terms == ["coop"]
        return {"coop": 4.}
    pes = SimpleNamespace(selected_losses=selected)
    row = {"ion_validation": {"response_rmse": [3., None, 4., None]}}
    score = validation_score({"sr": 2., "pes_coop": 3.}, {}, row, pes)
    assert score == pytest.approx(37.)


def test_training_anchors_cannot_score_angles():
    from types import SimpleNamespace
    from torchnep_qnep.accuracy import check_selection
    store = SimpleNamespace(n_energy=8, has_forces=True, has_virial=False)
    model = SimpleNamespace(charge_mode=0)
    pool = {"0": {"path": [{"group_id": "g"}]}}
    refs = [("train", 1), ("train", 2), ("valid", 1), ("valid", 2)]
    pes = SimpleNamespace(pools={("valid", k): pool for k in ("ang", "coop", "proj")},
                          _refs=lambda g: refs)
    assert check_selection({"pes_coop": 1, "pes_proj": 1}, store, model, pes, None) == 1
    with pytest.raises(ValueError, match="held-out"):
        check_selection({"pes_ang": 1}, store, model, pes, None)
    refs[-1] = ("train", 3)
    with pytest.raises(ValueError, match="held-out"):
        check_selection({"pes_proj": 1}, store, model, pes, None)


def test_iso_selection_and_metrics(tmp_path):
    import torch
    from types import SimpleNamespace
    from torchnep_qnep.accuracy import check_selection, validation_score, iso_metrics
    from torchnep_qnep.iso_loss import IsoLoss
    p = tmp_path / "accuracy.json"
    p.write_text(json.dumps({"score_weights": {"iso": 2}}))
    assert load_config(p)["score_weights"]["iso"] == 2
    store = SimpleNamespace(n_energy=2, has_forces=False, has_virial=False,
                            device=torch.device("cpu"), dtype=torch.float32)
    model = SimpleNamespace(charge_mode=0)
    frames = [dict(species=["Na", "Cl"], cell=torch.eye(3), charge=0, energy=e) for e in (1., 2.)]
    iso = IsoLoss(dict(e0=1, d0=1, pairs=[dict(a=0, b=1)]), frames, store, model, None)
    class Geometry:
        def forward(self, ids, **kwargs):
            assert not torch.is_grad_enabled()
            return {"E_relative": torch.tensor([0., 3.])[ids.long()]}
    assert check_selection({"iso": 2}, store, model, None, None, iso) == 0
    with pytest.raises(ValueError, match="held-out"):
        check_selection({"iso": 2}, store, model, None, None)
    metrics = iso_metrics(iso, Geometry())
    assert metrics == {"iso_rmse": 2., "iso_bias": -2., "iso_sign_accuracy": 1., "iso_count": 1, "iso_sign_count": 1}
    assert validation_score({"iso": 2}, {}, {"iso_validation": metrics}, None) == 8
    with pytest.raises(ValueError, match="iso"):
        validation_score({"iso": 2}, {}, {}, None)
    iso.threshold = 100
    iso.valid = torch.zeros_like(iso.valid)
    iso.valid_count = iso.valid.sum()
    assert iso_metrics(iso, Geometry())["iso_sign_accuracy"] is None
    empty = IsoLoss(dict(e0=1, d0=1, pairs=[]), frames, store, model, None)
    assert iso_metrics(empty)["iso_count"] == 0
    with pytest.raises(ValueError, match="held-out"):
        check_selection({"iso": 2}, store, model, None, None, empty)


def test_validation_iso_training(tmp_path):
    import torch
    from test_init_training import _inputs, _train
    cfg, train = _inputs(tmp_path)
    cfg.write_text(cfg.read_text().replace("type 2 Si O", "type 2 Na Cl"))
    def xyz(path, shift):
        path.write_text("".join(
            '2\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3:forces:R:3 '
            f'energy={-1 + 0.1*i + shift} pbc="T T T"\n'
            f'Na 4 4 4 0 0 0\nCl {6.2 + shift + i*0.2} 4 4 0 0 0\n'
            for i in range(2)))
    xyz(train, 0.)
    valid = tmp_path / "valid.xyz"
    xyz(valid, 0.05)
    ion = tmp_path / "ion.json"
    ion.write_text(json.dumps({"enabled": True, "validation_iso": {"e0": 1, "d0": 1, "pairs": [{"a": 0, "b": 1}]}}))
    accuracy = tmp_path / "selection.json"
    accuracy.write_text(json.dumps({"score_weights": {"iso": 1}}))
    out = tmp_path / "out"
    _train(cfg, train, out, valid_file=valid, ion_config=str(ion), accuracy_config=accuracy)
    history = json.loads((out / "history.json").read_text())
    row = next(x for x in history if "iso_validation" in x)
    assert np.isfinite(row["physics_score"])
    assert row["iso_validation"]["iso_count"] == 1
    assert row["iso_validation"]["iso_sign_count"] == 1
    assert (out / "nep_best_physics.txt").is_file()
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck.get("ion_config") is None
    assert np.isfinite(ck["selection"]["best"])
