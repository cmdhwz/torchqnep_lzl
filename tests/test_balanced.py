import json
from unittest.mock import Mock

import pytest

from torchnep_qnep.accuracy import balanced_score, load_config, validation_metrics, validation_score


@pytest.mark.parametrize("spec", [
    None, {}, {"tolerances": {}}, {"tolerances": {"unknown": 1}},
    {"tolerances": {"rmse_f": True}}, {"tolerances": {"rmse_f": float("nan")}},
    {"tolerances": {"rmse_f": 0}}, {"tolerances": {"rmse_f": 1}, "limit": {}},
    {"tolerances": {"rmse_f": 1}, "limits": {"rmse_e": 1}},
    {"tolerances": {"rmse_f": 1}, "weights": {"rmse_f": -1}},
    {"tolerances": {"rmse_f": 1}, "limits": {"rmse_f": float("inf")}},
])
def test_invalid_balanced(tmp_path, spec):
    path = tmp_path / "accuracy.json"
    path.write_text(json.dumps({"balanced": spec}))
    with pytest.raises(ValueError, match="balanced"):
        load_config(path)


def test_balanced_score(tmp_path):
    spec = dict(tolerances={"rmse_f": 2, "pes_ang": 4}, weights={"rmse_f": 2}, limits={"rmse_f": 4})
    path = tmp_path / "accuracy.json"
    path.write_text(json.dumps({"balanced": spec}))
    assert load_config(path)["balanced"] == spec
    metrics = {"rmse_f": 4, "pes_ang": 8}
    assert balanced_score(spec, metrics) == dict(score=10., eligible=True, fractions={"rmse_f": .8, "pes_ang": .2})
    metrics["rmse_f"] = 4.01
    assert not balanced_score(spec, metrics)["eligible"]
    zero = dict.fromkeys(metrics, 0.)
    assert balanced_score(spec, zero) == dict(score=0., eligible=True, fractions=zero)
    for invalid in ({}, {"rmse_f": float("nan")}):
        with pytest.raises(ValueError, match="rmse_f"):
            balanced_score(spec, invalid)


def test_combined_metrics_and_legacy_history():
    pes = Mock()
    pes.selected_losses.return_value = {"ang": 2., "proj": 3.}
    weights = {"pes_ang": 2., "iso": 1.}
    spec = {"tolerances": {"pes_ang": 1., "pes_proj": 1., "rmse_e": 2.}}
    row = {"iso_validation": {"iso_rmse": 3.}}
    metrics = validation_metrics(weights | spec["tolerances"], {"rmse_e": 4., "loss": 9.}, row, pes)
    assert metrics == {"pes_ang": 2., "iso": 3., "pes_proj": 3., "rmse_e": 4.}
    assert balanced_score(spec, metrics)["score"] == 9.
    pes.selected_losses.assert_called_once_with("valid", ["ang", "proj"])
    assert "selection_metrics" not in row
    assert validation_score(weights, {}, row, pes) == 13.
    assert row["selection_metrics"] == {"pes_ang": 2., "iso": 3.}
