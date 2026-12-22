import json
from types import SimpleNamespace

import pytest

from torchnep_qnep.accuracy import balanced_score, check_selection, load_config, validation_score
from torchnep_qnep.ion_loss import response_groups


def test_directed_group_scores(tmp_path):
    names = [f"{region}_{pair}" for pairs in (("na_o", "na_h", "cl_o", "cl_h"),
                                              ("na_na", "na_cl", "cl_na", "cl_cl"))
             for region in ("sr", "lr") for pair in pairs]
    weights = dict.fromkeys(names, 2.)
    spec = dict(tolerances=dict.fromkeys(names, 2.), limits={"lr_na_cl": 13.})
    path = tmp_path / "accuracy.json"
    path.write_text(json.dumps(dict(score_weights=weights, balanced=spec)))
    cfg = load_config(path)
    values = list(range(1, 17))
    result = dict(response_rmse=values, response_counts=[1]*16,
                  slope=[0]*16, response_relative=[0]*16)
    result["by_channel"] = response_groups(result, {"sr", "lr", "sr_ii", "lr_ii"})
    row = {"ion_validation": result}
    assert validation_score(cfg["score_weights"], {}, row, None) == 2 * sum(x*x for x in values)
    assert row["selection_metrics"] == dict(zip(names, values))
    balance = balanced_score(cfg["balanced"], row["selection_metrics"])
    assert balance["score"] == sum(x*x for x in values) / 4
    assert not balance["eligible"]
    assert validation_score({"sr": 1., "sr_cl_h": 1.}, {}, row, None) == pytest.approx(7.5 + 16.)


def test_group_requires_observed_validation_pair():
    store = SimpleNamespace(n_energy=0, has_forces=False, has_virial=False)
    model = SimpleNamespace(charge_mode=0)
    counts = [0]*16
    counts[14] = 1
    ion = SimpleNamespace(channels={"lr_ii"}, calibration={"counts": counts})
    assert check_selection(["lr_cl_na"], store, model, None, ion) == 0
    for name in ("lr_na_cl", "sr_cl_na", "lr_cl_h"):
        with pytest.raises(ValueError, match=name):
            check_selection([name], store, model, None, ion)
    with pytest.raises(ValueError, match="lr_cl_na"):
        check_selection(["lr_cl_na"], store, model, None, None)
    with pytest.raises(ValueError, match="lr_cl_na"):
        validation_score({"lr_cl_na": 1.}, {}, {}, None)


def test_conflict_switch(tmp_path):
    path = tmp_path / "accuracy.json"
    cfg = dict(gradient_batches=1, gradient_conflicts=True)
    path.write_text(json.dumps(cfg))
    assert load_config(path) == cfg
    path.write_text(json.dumps(dict(gradient_mode="off", gradient_conflicts=True)))
    assert load_config(path) == {}
    for invalid, key in ((dict(gradient_conflicts=True), "gradient_batches"),
                         (dict(cfg, gradient_conflicts=1), "gradient_conflicts")):
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match=key):
            load_config(path)
