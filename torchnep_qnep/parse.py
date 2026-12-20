"""``nep.in`` parsing for NEP and qNEP training.

Reuses :func:`torchnep.data.parse_nep_in` for every keyword TorchNEP already
knows (type/cutoff/n_max/basis_size/l_max/neuron/zbl/lambda_*/lr/batch/epoch/...)
and adds the qNEP + two-step keywords TorchNEP rejects:

    model nep                  # ordinary NEP4
    model qnep3                # choose qnep2 or qnep3 for TorchNEP
    lambda_q 0.1               # weight of the total-charge residual RMSE
    type_weight 5 1 1 1 1 5    # force-loss weight per element (GPUMD keyword)

    stage2 1                   # two-step training (GPUMD's 两步法)
    start_stage2 400           # epoch at which stage 2 starts
    stage2_lr 0.001
    stage2_batch 64            # optional: bigger batch, smaller LR ...
    stage2_lambda_e 1.0        # ... and energy-heavy weights in stage 2
    stage2_lambda_f 0.05
    stage2_lambda_v 0.1

``stage2_*`` weights/lr/batch fall back to the stage-1 values when unset, so
``stage2 1`` alone is enough for the standard two-step schedule.
"""

from __future__ import annotations

import os
import tempfile
from typing import Dict, Any

from torchnep.data import parse_nep_in

# Extra keywords understood only by this trainer (torchnep rejects them).
QNEP_ONLY_KEYWORDS = {
    "model", "charge_mode", "lambda_q", "flip_charge", "type_weight",
    "stage2_batch", "stage2_weight_decay", "generation", "output_interval",
    "charge_init", "energy_reference", "use_gpumd_qscaler", "valid_interval",
    "prediction", "output_descriptor", "fine_tune",
    "import_q_scaler", "seed", "population", "save_potential", "sigma0",
    "lambda_1", "lambda_2", "lambda_shear", "force_delta",
}


# GPUMD keywords this trainer accepts but does not act on: the SNES-specific
# ones have no meaning for a gradient optimiser, and the L1/L2 regularisers are
# covered by ``weight_decay``.
_IGNORED = {"population", "sigma0", "save_potential", "seed", "lambda_1",
            "lambda_2", "lambda_shear", "force_delta", "import_q_scaler",
            "fine_tune", "prediction", "output_descriptor"}


def _strip_qnep_lines(path: str) -> str:
    """Return the nep.in text with qNEP-only keywords commented out."""
    with open(path) as f:
        lines = f.readlines()
    out = []
    for line in lines:
        stripped = line.split("#")[0].strip()
        if stripped:
            key = stripped.split()[0].lower()
            if key in QNEP_ONLY_KEYWORDS:
                out.append("# " + line)
                continue
        out.append(line)
    return "".join(out)


def parse_qnep_in(path: str) -> Dict[str, Any]:
    """Parse a qNEP ``nep.in`` into the TorchNEP config dict + qNEP keys."""
    extras: Dict[str, Any] = {}

    with open(path) as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.split("#")[0].strip()
            if not line:
                continue
            parts = line.split()
            key = parts[0].lower()
            try:
                if key in ("model", "charge_mode"):
                    if len(parts) != 2 or "charge_mode" in extras:
                        raise ValueError("specify one model or charge_mode")
                    if key == "model":
                        modes = {"nep": 0, "nep4": 0, "qnep2": 2, "qnep3": 3}
                        mode = modes.get(parts[1].lower())
                    else:
                        mode = int(parts[1])
                    if mode not in (0, 2, 3):
                        raise ValueError("use model nep, qnep2 or qnep3 (charge_mode 0, 2 or 3)")
                    extras["charge_mode"] = mode
                elif key == "lambda_q":
                    extras["lambda_q"] = float(parts[1])
                elif key == "flip_charge":
                    extras["flip_charge"] = int(parts[1]) != 0
                elif key == "type_weight":
                    extras["type_weight"] = [float(x) for x in parts[1:]]
                elif key == "stage2_batch":
                    extras["stage2_batch_size"] = int(parts[1])
                elif key == "stage2_weight_decay":
                    extras["stage2_weight_decay"] = float(parts[1])
                elif key == "generation":
                    # accepted for GPUMD-config compatibility: converted to
                    # epochs by the caller if 'epoch' is absent.
                    extras["_generation"] = int(parts[1])
                elif key == "output_interval":
                    extras["output_interval"] = max(1, int(parts[1]))
                elif key == "charge_init":
                    extras["charge_init"] = float(parts[1])
                elif key == "energy_reference":
                    # "energy_reference 0" (WPE/legacy-compatible) or an
                    # explicit per-element list
                    if len(parts) == 2 and parts[1].lower() in ("auto", "zero"):
                        extras["energy_reference_mode"] = parts[1].lower()
                    elif len(parts) == 2 and parts[1] == "0":
                        extras["energy_reference_mode"] = "zero"
                    else:
                        extras["energy_reference_mode"] = ",".join(parts[1:])
                elif key == "use_gpumd_qscaler":
                    extras["use_gpumd_qscaler"] = int(parts[1]) != 0
                elif key == "valid_interval":
                    extras["valid_interval"] = max(1, int(parts[1]))
            except (IndexError, ValueError) as exc:
                raise ValueError(f"{path}, line {lineno}: {exc}") from None
            if key in _IGNORED:
                extras.setdefault("_ignored", []).append(key)

    # Parse everything else with TorchNEP's own (strict) parser.
    fd, tmp = tempfile.mkstemp(suffix=".nep_in")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(_strip_qnep_lines(path))
        try:
            config = parse_nep_in(tmp)
        except ValueError as exc:
            raise ValueError(str(exc).replace(os.path.basename(tmp), str(path))) from None
    finally:
        os.unlink(tmp)

    config.update(extras)

    # ---- defaults --------------------------------------------------------
    # GPUMD's model-free nep.in selects ordinary NEP. Retain the old
    # qNEP shorthand when an explicit charge option is present.
    charge_keys = {"lambda_q", "charge_init", "flip_charge"}
    config.setdefault("charge_mode", 3 if charge_keys.intersection(extras) else 0)
    _check_gpumd_layout(config)
    if config["charge_mode"] and config.get("zbl_flexible") is not None:
        raise ValueError("GPUMD qNEP requires a numeric ZBL radius")
    if config["charge_mode"] and config.get("cutoff_radial_per_type") is not None:
        raise ValueError("GPUMD qNEP supports only uniform cutoffs")
    if not config["charge_mode"]:
        if config.get("lambda_q", 0) != 0:
            raise ValueError("model nep has no charges: omit lambda_q or set lambda_q 0")
        config["lambda_q"] = 0.0
    config.setdefault("lambda_q", 0.1)          # GPUMD's lambda_q default
    config.setdefault("flip_charge", False)
    config.setdefault("stage2_batch_size", None)
    config.setdefault("stage2_weight_decay", None)
    config.setdefault("output_interval", 1)
    config.setdefault("valid_interval", 1)
    config.setdefault("charge_init", 0.05)

    if config.get("_ignored"):
        config["_ignored"] = sorted(set(config["_ignored"]))

    nt = config["num_types"]
    tw = config.get("type_weight")
    if tw is not None and len(tw) != nt:
        raise ValueError(
            f"type_weight has {len(tw)} values for {nt} elements")
    return config


def _check_gpumd_layout(cfg):
    """Check master format_version 1 limits before launching training."""
    for key, low, high in (("n_max_radial", 0, 15), ("n_max_angular", 0, 14),
                           ("basis_size_radial", 0, 16), ("basis_size_angular", 0, 16),
                           ("neuron", 1, 300)):
        if not low <= cfg[key] <= high:
            raise ValueError(f"GPUMD requires {low} <= {key} <= {high}")
    if not 3 <= cfg["cutoff_angular"] <= cfg["cutoff_radial"] <= 100:
        raise ValueError("GPUMD requires 3 <= angular cutoff <= radial cutoff <= 100")
    lm = cfg["l_max"]
    if (not 3 <= len(lm) <= 7 or not 2 <= lm[0] <= 8 or lm[1] not in (0, 1, 2)
            or any(v not in (0, 1) for v in lm[2:])):
        raise ValueError("Invalid GPUMD l_max, expected e.g. l_max 4 2 0")
    angular = (cfg["n_max_angular"] + 1) * (lm[0] + sum(v > 0 for v in lm[1:]))
    if angular > 135 or angular + cfg["n_max_radial"] + 1 > 150:
        raise ValueError("GPUMD allows up to 135 angular and 150 total descriptors")


def describe(config: dict) -> str:
    """One-line summary of the architecture (for logs)."""
    mode = {0: "nep", 2: "qnep2", 3: "qnep3"}.get(config.get("charge_mode"), "?")
    return (f"{mode}, {config['num_types']} types {config['type_names']}, "
            f"cutoff {config['cutoff_radial']}/{config['cutoff_angular']} A, "
            f"n_max {config['n_max_radial']}/{config['n_max_angular']}, "
            f"basis {config['basis_size_radial']}/{config['basis_size_angular']}, "
            f"l_max {config['l_max']}, neuron {config['neuron']}")
