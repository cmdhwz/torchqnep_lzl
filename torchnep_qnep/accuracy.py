"""Optional accuracy experiment helpers."""
import json
import math

import numpy as np
import torch

from .ion_loss import _CHANNELS, _GROUPS, _II

_ION_GROUPS = {
    f"{term[:2]}_{pair.lower().replace('-', '_')}": (channel, pair, 4*i + j)
    for i, (channel, term) in enumerate(_CHANNELS.items())
    for j, pair in enumerate(_II if term.endswith("_ii") else _GROUPS)
}
METRICS = {*_ION_GROUPS, "rmse_e", "rmse_f", "rmse_v", "rmse_q", "pes_ang", "pes_coop", "pes_proj", "sr", "lr", "sr_ii", "lr_ii", "iso"}


def load_config(path):
    if path is None:
        return {}
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    allowed = {"gradient_batches", "gradient_targets", "gradient_interval", "gradient_bounds",
               "gradient_mode", "gradient_terms", "gradient_budget", "gradient_on_restart",
               "gradient_on_transition", "gradient_conflicts", "ema", "balanced", "score_weights", "cosine_warmup", "groups", "radial_metric_ridge",
               "lr_multipliers", "stage2_keep_moments", "residual_top_k", "stages"}
    if not isinstance(cfg, dict) or set(cfg) - allowed:
        raise ValueError("invalid accuracy configuration keys")
    for key, lower in (("gradient_batches", 1), ("cosine_warmup", 0)):
        if key in cfg and (type(cfg[key]) is not int or cfg[key] < lower):
            raise ValueError(f"invalid {key}")
    if "ema" in cfg:
        ema = cfg["ema"]
        if (not isinstance(ema, dict) or set(ema) - {"decay", "start", "interval"}
                or type(ema.get("decay")) not in (float, int) or not 0 < ema["decay"] < 1
                or any(type(ema.get(k, 1)) is not int or ema.get(k, 1) < 1 for k in ("start", "interval"))):
            raise ValueError("ema requires decay in (0, 1) and positive epoch start/interval")
    if cfg.get("gradient_mode") == "off":
        cfg = {k: v for k, v in cfg.items() if not k.startswith("gradient_")}
    if any(k.startswith("gradient_") for k in cfg):
        from .gradient_probe import validate_probe_mode
        if "gradient_batches" not in cfg:
            raise ValueError("gradient_batches required for diagnostics")
        validate_probe_mode(cfg.get("gradient_mode", "full"), cfg.get("gradient_terms"))
        for key in ("gradient_on_restart", "gradient_on_transition", "gradient_conflicts"):
            if key in cfg and type(cfg[key]) is not bool:
                raise ValueError(f"{key} must be boolean")
        if "gradient_budget" in cfg:
            budget = cfg["gradient_budget"]
            if type(budget) not in (float, int) or not 0 < budget <= 1:
                raise ValueError("gradient_budget must be in (0, 1]")
    if "lr_multipliers" in cfg:
        values = cfg["lr_multipliers"]
        if not isinstance(values, dict) or set(values) - {"radial", "angular", "hidden", "output"}:
            raise ValueError("invalid lr_multipliers")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values.values()):
            raise ValueError("lr_multipliers must be finite and positive")
    if "stage2_keep_moments" in cfg and type(cfg["stage2_keep_moments"]) is not bool:
        raise ValueError("stage2_keep_moments must be a boolean")
    if "residual_top_k" in cfg and (type(cfg["residual_top_k"]) is not int or cfg["residual_top_k"] <= 0):
        raise ValueError("residual_top_k must be a positive integer")
    if "gradient_interval" in cfg and ("gradient_batches" not in cfg or type(cfg["gradient_interval"]) is not int or cfg["gradient_interval"] <= 0):
        raise ValueError("gradient_interval requires gradient_batches and a positive integer")
    if "gradient_bounds" in cfg:
        b = cfg["gradient_bounds"]
        if ("gradient_targets" not in cfg or not isinstance(b, list) or len(b) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in b)
                or not 0 < b[0] <= 1 <= b[1]):
            raise ValueError("invalid gradient_bounds")
    if "radial_metric_ridge" in cfg:
        value = cfg["radial_metric_ridge"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("radial_metric_ridge must be finite and positive")
    if "gradient_targets" in cfg and ("gradient_batches" not in cfg or not isinstance(cfg["gradient_targets"], dict)):
        raise ValueError("gradient_targets requires gradient_batches and must be a dictionary")
    if "balanced" in cfg:
        spec = cfg["balanced"]
        if not isinstance(spec, dict) or set(spec) - {"tolerances", "weights", "limits"} or not spec.get("tolerances"):
            raise ValueError("invalid balanced configuration")
        names = METRICS
        for key in ("tolerances", "weights", "limits"):
            values = spec.get(key, {})
            if not isinstance(values, dict) or set(values) - names:
                raise ValueError(f"invalid balanced {key}")
            if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values.values()):
                raise ValueError(f"balanced {key} must be finite and positive")
            if key == "tolerances":
                names = set(values)
    if "score_weights" in cfg:
        weights = cfg["score_weights"]
        if not isinstance(weights, dict) or not weights or set(weights) - METRICS:
            raise ValueError("invalid score_weights")
        for value in weights.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("score weights must be finite and positive")
    if "groups" in cfg and (not isinstance(cfg["groups"], list) or any(type(x) not in (str, int) for x in cfg["groups"])):
        raise ValueError("groups must be a list of strings or integers")
    return cfg


def prepare_groups(n, groups):
    if groups is None:
        return None
    if len(groups) != n:
        raise ValueError("one group is required per training frame")
    bins = {}
    for i, key in enumerate(groups):
        bins.setdefault(key, []).append(i)
    return [np.asarray(ids) for ids in bins.values()]


def training_order(rng, n, bins=None):
    if bins is None:
        return rng.permutation(n)
    # Each group fills its own equal-width strata across the epoch.
    indices = np.empty(n, dtype=np.int64)
    ranks = rng.random(n)
    start = 0
    for ids in bins:
        end = start + len(ids)
        indices[start:end] = rng.permutation(ids)
        ranks[start:end] += np.arange(len(ids))
        ranks[start:end] /= len(ids)
        start = end
    return indices[ranks.argsort()]


def cosine_lr(epoch, length, warmup, peak, stop):
    if warmup >= length or not 0 <= stop <= peak:
        raise ValueError("cosine_warmup must be shorter than each stage and stop_lr <= lr")
    if length == 1:
        return peak
    if warmup and epoch < warmup:
        return peak * (epoch + 1) / warmup
    peak_epoch = max(0, warmup - 1)
    t = (epoch - peak_epoch) / (length - 1 - peak_epoch)
    return stop + (peak - stop) * (1 + math.cos(math.pi * t)) / 2


def _score_term(name, metrics, tolerance=1.):
    value = metrics.get(name)
    if value is None or not math.isfinite(float(value)):
        raise ValueError(f"missing or invalid score metric: {name}")
    ratio = float(value) / tolerance
    return ratio if name.startswith("pes_") else ratio ** 2


def weighted_score(weights, metrics):
    return sum((weight * _score_term(name, metrics) for name, weight in weights.items()), 0.)


def balanced_score(spec, metrics):
    weights = spec.get("weights", {})
    terms = {name: weights.get(name, 1.) * _score_term(name, metrics, tol)
             for name, tol in spec["tolerances"].items()}
    score = sum(terms.values())
    eligible = all(metrics[name] <= limit for name, limit in spec.get("limits", {}).items())
    fractions = {name: value / score if score else 0. for name, value in terms.items()}
    return dict(score=score, eligible=eligible, fractions=fractions)


def check_selection(weights, store, model, pes, ion_val, iso_val=None):
    available = dict(rmse_e=store.n_energy, rmse_f=store.has_forces,
                     rmse_v=store.has_virial, rmse_q=model.charge_mode)
    anchors = set()
    for name in weights:
        if name.startswith("pes_"):
            term = name[4:]
            pool = pes.pools["valid", term] if pes is not None else {}
            if not pool:
                raise ValueError(f"No validation groups for {name}")
            for paths in pool.values():
                for groups in paths.values():
                    for group in groups:
                        refs = pes._refs(group)
                        required = refs[:2] if term == "ang" else refs[2:]
                        if any(split != "valid" for split, _ in required):
                            raise ValueError(f"{name} requires held-out validation frames")
                        if term == "coop" and any(split == "train" for split, _ in refs[:2]):
                            anchors.add(group["group_id"])
        elif name == "iso":
            if iso_val is None or not iso_val.ids:
                raise ValueError("iso requires held-out validation pairs")
        elif name in available:
            if not available[name]:
                raise ValueError(f"No validation labels for {name}")
        elif name in _ION_GROUPS:
            channel, _, idx = _ION_GROUPS[name]
            if ion_val is None or _CHANNELS[channel] not in ion_val.channels:
                raise ValueError(f"{name} requires a matching validation_response channel")
            counts = (ion_val.calibration or {}).get("counts", [])
            if idx >= len(counts) or counts[idx] <= 0:
                raise ValueError(f"No validation targets for {name}")
        elif ion_val is None or name not in ion_val.channels:
            raise ValueError(f"{name} requires a matching validation_response channel")
    return len(anchors)


def validation_metrics(names, val, row, pes):
    metrics = dict(val)
    terms = [k[4:] for k in names if k.startswith("pes_")]
    if terms:
        losses = pes.selected_losses("valid", terms)
        metrics.update({"pes_" + k: v for k, v in losses.items()})
    metrics["iso"] = row.get("iso_validation", {}).get("iso_rmse")
    ion = row.get("ion_validation", {})
    for name in names:
        if name in _ION_GROUPS:
            channel, pair, _ = _ION_GROUPS[name]
            metrics[name] = ion.get("by_channel", {}).get(channel, {}).get(pair, {}).get("rmse")
    response = ion.get("response_rmse", [])
    for i, key in enumerate(("sr", "lr", "sr_ii", "lr_ii")):
        values = [x for x in response[4*i:4*i+4] if x is not None]
        if values:
            metrics[key] = math.sqrt(sum(v*v for v in values) / len(values))
    return {name: metrics.get(name) for name in names}


def validation_score(weights, val, row, pes):
    metrics = validation_metrics(weights, val, row, pes)
    score = weighted_score(weights, metrics)
    row["selection_metrics"] = metrics
    return score


def iso_metrics(iso_val, geometry=None):
    pending = {}
    with torch.no_grad():
        iso_val.loss(geometry, None, pending)
        keys = ("iso_rmse", "iso_bias", "iso_sign_accuracy", "iso_count", "iso_sign_count")
        zero = pending["iso_count"].new_zeros((), dtype=iso_val.store.dtype)
        values = torch.stack([pending.get(k, zero).to(dtype=iso_val.store.dtype) for k in keys]).cpu().tolist()
    result = dict(zip(keys, values))
    result["iso_count"] = int(result["iso_count"])
    result["iso_sign_count"] = int(result["iso_sign_count"])
    if not result["iso_count"]:
        result["iso_rmse"] = result["iso_bias"] = None
    if not result["iso_sign_count"]:
        result["iso_sign_accuracy"] = None
    return result
