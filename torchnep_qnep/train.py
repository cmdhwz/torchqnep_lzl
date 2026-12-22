"""NEP4, qNEP2 and qNEP3 training with analytical forces and AdamW.

Training uses weighted squared errors. The progress log reports weighted
RMSEs for energy per atom, force components and virial per atom. Only qNEP
fits the additional total charge residual. All modes share the scheduler,
checkpoint format and optional second stage.
"""

from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor
import math
import os
import time
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from torchnep.train import (compute_max_neighbors, compute_q_scaler,
                            iter_collated, _VIRIAL_6)
from .data import (QNEPDataStore, compute_energy_reference, read_qnep_xyz,
                   training_structures)
from .model import QNEPModel
from .parse import describe, parse_qnep_in

__all__ = ["train_qnep"]


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def _timed(t0: float) -> str:
    s = time.time() - t0
    return f"{int(s // 60)}m{int(s % 60):02d}s"


# ---------------------------------------------------------------------------
# Config plumbing
# ---------------------------------------------------------------------------
def _stage_overrides(config: dict) -> Tuple[dict, dict]:
    """Split the config into the stage-1 and stage-2 hyper-parameters."""
    s1 = dict(
        lr=config.get("lr", 0.01),
        batch=config.get("batch_size", 32),
        lambda_e=config.get("lambda_e", 0.01),
        lambda_f=config.get("lambda_f", 1.0),
        lambda_v=config.get("lambda_v", 0.01),
        weight_decay=config.get("weight_decay", 1e-4),
    )
    s2 = dict(s1)
    if config.get("stage2"):
        s2.update(
            lr=config.get("stage2_lr", 1e-3),
            batch=config.get("stage2_batch_size") or s1["batch"],
            lambda_e=config.get("stage2_pref_e", 1.0),
            lambda_f=config.get("stage2_pref_f", 0.05),
            lambda_v=config.get("stage2_pref_v", 0.1),
            weight_decay=(config.get("stage2_weight_decay")
                          if config.get("stage2_weight_decay") is not None
                          else s1["weight_decay"]),
        )
    return s1, s2


def _ion_options(path):
    if path is None:
        return None
    with open(path, encoding="utf-8") as f:
        options = json.load(f)
    if not isinstance(options, dict) or not isinstance(options.get("enabled", False), bool):
        raise ValueError("ion config enabled must be a boolean")
    return options if options.get("enabled", False) else None

def _load_checkpoint(output_dir, restart):
    path = os.path.join(output_dir, "checkpoint.pt")
    return torch.load(path, map_location="cpu", weights_only=False) if restart and os.path.exists(path) else None


def _schedule_lr(optim, cfg, stage, epoch, start2, bad, patience, factor, stop_lr):
    patience = int(cfg.get("stage2_scheduler_patience", patience)) if stage == 2 else patience
    factor = float(cfg.get("stage2_scheduler_factor", factor)) if stage == 2 else factor
    step = cfg.get("lr_scheduler", "plateau") == "step"
    due = ((epoch + 1 - (start2 if stage == 2 else 0)) % patience == 0) if step and patience > 0 else bad >= patience
    if patience > 0 and due:
        for group in optim.param_groups:
            group["lr"] = max(group["lr"] * factor, stop_lr)
        return 0
    return bad

def _restart_signature(n_frames, valid_ratio, valid_frames, cfg):
    return (n_frames, valid_ratio, valid_frames, tuple(cfg["type_names"]), cfg["charge_mode"])


def _split_indices(n: int, valid_ratio: Optional[float], run_seed: int):
    if n < 1 or (valid_ratio is not None and not 0 <= valid_ratio < 1):
        raise ValueError("invalid dataset size or validation ratio")
    if not valid_ratio:
        return list(range(n)), None
    if n < 2:
        raise ValueError("validation split requires at least two frames")
    rng = np.random.default_rng(run_seed)
    perm = rng.permutation(n)
    n_val = min(n - 1, max(1, int(round(valid_ratio * n))))
    return sorted(perm[n_val:].tolist()), sorted(perm[:n_val].tolist())


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def _evaluate(model: QNEPModel, store, batch_size: int, indices: List[int],
              cfg: dict, lambdas: dict,
              backend: str = "auto", outputs=None) -> Dict[str, float]:
    """Weighted loss + unweighted RMSEs on ``indices`` (no grad)."""
    if not indices:
        return {"loss": float("nan"), "rmse_e": float("nan"),
                "rmse_f": float("nan"), "rmse_v": float("nan"),
                "rmse_q": float("nan"), "q_mag": float("nan")}
    was_training = model.training
    model.eval()
    dtype, dev = store.dtype, store.device
    tw = cfg.get("type_weight")
    tw_t = torch.tensor(tw, dtype=dtype, device=dev) if tw else None

    se_e = n_e = se_f = n_f = se_v = n_v = se_q = n_q = 0.0
    q_mag = 0.0
    n_atoms = 0
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        batch = store.collate(idx)
        out = model.compute_properties_qnep(
            batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
            batch["batch_koff"], need_forces=store.has_forces,
            need_virial=store.has_virial, backend=backend)
        na = batch["natoms"].to(dtype)
        fw = batch["weight"]

        de = out["Etot"] / na - batch["energy"] / na
        se_e += (fw * batch["energy_mask"].to(dtype) * de ** 2).sum()
        n_e += batch["energy_mask"].sum()

        if store.has_forces:
            df = out["forces"] - batch["forces"]
            if tw_t is not None:
                df = df * tw_t[batch["atom_types"]].unsqueeze(-1)
            se_f += (fw[batch["struct_idx"]].unsqueeze(-1) * batch["force_mask"].to(dtype).unsqueeze(-1) * df ** 2).sum() / 3.0
            n_f += batch["force_mask"].sum()

        if store.has_virial:
            v_sys = torch.zeros(batch["num_structures"], 9, dtype=dtype,
                                device=dev)
            v_sys.index_add_(0, batch["struct_idx"], out["virial"])
            dv = ((v_sys[:, _VIRIAL_6] - batch["virial"][:, _VIRIAL_6])
                  / na.unsqueeze(-1))
            se_v += (fw.unsqueeze(-1) * batch["virial_mask"].to(dtype).unsqueeze(-1) * dv ** 2).sum() / 6.0
            n_v += batch["virial_mask"].sum()

        if outputs is not None:
            outputs.append((out["Etot"].detach().cpu(), out["q"].detach().cpu(),
                            out["forces"].detach().cpu() if store.has_forces else None,
                            v_sys.cpu() if store.has_virial else None))

        q_tot = torch.zeros(batch["num_structures"], dtype=dtype, device=dev)
        q_tot.index_add_(0, batch["struct_idx"], out["q"])
        dq = (q_tot - batch["charge"]) / na
        se_q += (dq ** 2).sum()
        n_q += batch["num_structures"]
        q_mag += out["q"].abs().sum()
        n_atoms += int(batch["N"])

    se_e, n_e, se_f, n_f, se_v, n_v, se_q, n_q, q_mag = torch.stack(
        [torch.as_tensor(x, device=dev, dtype=dtype) for x in
         (se_e, n_e, se_f, n_f, se_v, n_v, se_q, n_q, q_mag)]).tolist()
    rmse_e = math.sqrt(se_e / max(n_e, 1))
    rmse_f = math.sqrt(se_f / max(n_f, 1))
    rmse_v = math.sqrt(se_v / max(n_v, 1))
    rmse_q = math.sqrt(se_q / max(n_q, 1))
    loss = (lambdas["lambda_e"] * rmse_e**2 + lambdas["lambda_f"] * rmse_f**2
            + lambdas["lambda_v"] * rmse_v**2 + lambdas["lambda_q"] * rmse_q**2)
    model.train(was_training)
    return {"loss": loss, "rmse_e": rmse_e, "rmse_f": rmse_f,
            "rmse_v": rmse_v, "rmse_q": rmse_q,
            "q_mag": q_mag / max(n_atoms, 1)}


def _fmt_metrics(m: Dict[str, float], charged: bool = True) -> str:
    line = (f"loss {m['loss']:.5f}  E {m['rmse_e']:.5f} eV/atom  "
            f"F {m['rmse_f']:.5f} eV/A  V {m['rmse_v']:.5f} eV/atom")
    if charged:
        line += f"  Q {m['rmse_q']:.2e}  <|q|> {m['q_mag']:.3f}"
    return line


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------
def train_qnep(config_file: str = "nep.in",
               data_file: str = "train.xyz",
               valid_file: Optional[str] = None,
               valid_ratio: Optional[float] = None,
               output_dir: str = "output",
               device: Optional[str] = None,
               run_seed: Optional[int] = None,
               restart: bool = False,
               finetune_from: Optional[str] = None,
               neighbor_mode: str = "compact",
               dtype: str = "float32",
               backend: str = "auto",
               checkpoint_interval: int = 25,
               time_budget: Optional[float] = None,
               energy_key: str = "energy",
               export_legacy: Optional[bool] = None,
               accelerator: str = "auto",
               pes_config: Optional[str] = None,
               ion_config: Optional[str] = None,
               **overrides) -> dict:
    """Train NEP4, qNEP2 or qNEP3 with TorchNEP.

    Parameters
    ----------
    config_file : ``nep.in`` with TorchNEP keywords and a model selection.
        GPUMD spellings (``batch``/``generation``/``type_weight``) and the
        two-stage block (``stage2 1``, ``start_stage2``, ``stage2_*``) are
        accepted.
    data_file : extended XYZ with ``Lattice=``, ``energy=``, ``virial=`` and
        per-atom forces.  Charges are NOT needed — qNEP learns latent charges.
    output_dir : receives ``nep_best.txt`` / ``nep_final.txt`` /
        ``loss.out`` / ``prediction`` files / ``checkpoint.pt``.
    restart : Resume from ``<output_dir>/checkpoint.pt``.
    finetune_from : initialise weights from a matching GPUMD ``nep.txt``.
    time_budget : wall-clock seconds (e.g. 3600).  After the first epoch the
        epoch count is clamped so the run finishes inside the budget.
    export_legacy : also write ``nep4_charge2`` copies (``*_legacy.txt``) for
        ``gpumd-wpe``.  Defaults to True for zero-reference ``model qnep2`` runs, which is
        the only charge model WPE can read; ``qnep3`` (the extra self-energy
        term changes every energy) is never exported this way.

    accelerator : "auto" selects cached training on one NVIDIA GPU with
        compact neighbors, FP32 and the optional CUDA bindings (fast extra).
        "eager" always streams batches. With physical losses, "cuda" and
        GPU "auto" fuse predictions at the selected dtype. Otherwise "cuda" requires the cache.
        For qNEP, memory includes 40 * sum(natoms**2) bytes for electrostatics
        plus pair tables and batch workspace. The cache is rebuilt from the
        input at startup. Atomic sums may cause FP32 roundoff differences.

    Returns the final metrics dict (also written to ``metrics.json``).
    ``training_seconds`` includes validation and model writes inside the
    loop. ``wall_seconds`` also includes setup and the final predictions.
    """
    from .physics import options as physics_options
    pes_options = physics_options(pes_config, dtype, accelerator, valid_ratio, valid_file)
    ion_options = _ion_options(ion_config)
    ion_validation_spec = ion_options.pop("validation_response", None) if ion_options is not None else None
    if ion_validation_spec is not None:
        if valid_file is None:
            raise ValueError("ion validation_response requires an explicit valid_file")
        response = ion_options.get("response")
        root = os.path.dirname(ion_config)
        if response and os.path.realpath(os.path.join(root, response["file"])) == os.path.realpath(os.path.join(root, ion_validation_spec["file"])):
            raise ValueError("training and validation response files must be separate")
    if ion_options is not None:
        from .ion_loss import resolve_weights
        if ion_validation_spec is not None and set(ion_options) == {"enabled"}:
            ion_options = None
    if ion_options is not None:
        ion_weights = resolve_weights(ion_options)
        if not any(ion_weights.values()) and not ion_options.get("log_only"):
            ion_options = None
    if ion_options is not None and valid_file is None and valid_ratio not in (None, 0):
        raise ValueError("ion loss requires an independent validation file or valid_ratio=0")
    os.makedirs(output_dir, exist_ok=True)
    t_start = time.time()

    # ---- config ----------------------------------------------------------
    cfg = parse_qnep_in(config_file)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if time_budget is not None:
        cfg["time_budget"] = float(time_budget)

    # Keep the *input* file next to the outputs.  ``config_used.json`` holds
    # the parsed dict, but it is not the file you hand to the trainer, and
    # reconstructing one from it is lossy (comments, ordering, ``--seed`` etc.
    # live outside it).  A run directory without its nep.in cannot be repeated.
    if os.path.abspath(config_file) != os.path.abspath(
            os.path.join(output_dir, "nep.in")):
        try:
            import shutil
            shutil.copyfile(config_file, os.path.join(output_dir, "nep.in"))
        except OSError:
            pass

    _log("NEP / qNEP trainer (TorchNEP backend)")
    _log("=" * 78)
    _log(f"config : {config_file}")
    _log(f"model  : {describe(cfg)}")
    if cfg.get("_ignored"):
        _log(f"         ignoring GPUMD-only keywords: "
             f"{', '.join(cfg['_ignored'])}")
    _log(f"data   : {data_file}")

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if accelerator not in ("auto", "eager", "cuda"):
        raise ValueError(f"Unknown accelerator: {accelerator}")
    if accelerator == "cuda" and dev.type != "cuda":
        raise ValueError("--accelerator cuda requires an NVIDIA GPU")
    physics_cuda = pes_options is not None and dev.type == "cuda" and accelerator != "eager"
    if physics_cuda:
        _log(f"PES CUDA: {dtype} fused prediction batches")
    dt = torch.float64 if dtype == "float64" else torch.float32
    # gpumd-wpe reads only the legacy qnep2 layout, so a qnep2 run is almost
    # always destined for it; qnep3 has no exact legacy form (self-energy).
    if export_legacy is None:
        export_legacy = (cfg.get("charge_mode") == 2 and
                         cfg.get("energy_reference_mode") == "zero")
    if export_legacy and cfg.get("charge_mode") != 2:
        raise ValueError(
            "export_legacy needs model qnep2: the legacy layout has no "
            "self-energy term, so a qnep3 model would not mean the same "
            "thing to gpumd-wpe")
    ck = _load_checkpoint(output_dir, restart)
    if ck is not None:
        run_seed = ck.get("run_seed", run_seed)
    if run_seed is None:
        run_seed = int(np.random.default_rng().integers(1, 2 ** 31 - 1))
    torch.manual_seed(run_seed)
    np.random.seed(run_seed % (2 ** 32 - 1))
    _log(f"device : {dev}  seed {run_seed}  precision {dtype}")

    # ---- data ------------------------------------------------------------
    frames = read_qnep_xyz(data_file, energy_key=energy_key)
    n_frames, n_atoms = len(frames), sum(f["natoms"] for f in frames)
    _log(f"         {n_frames} frames, {n_atoms} atoms")

    if valid_file is not None:
        train_frames = frames
        val_frames = read_qnep_xyz(valid_file, energy_key=energy_key)
        _log(f"valid  : {len(val_frames)} frames from {valid_file}")
    else:
        keep, held = _split_indices(n_frames, valid_ratio, run_seed)
        train_frames = [frames[i] for i in keep]
        val_frames = [frames[i] for i in held] if held else None
        if val_frames:
            _log(f"valid  : {len(val_frames)} held-out frames "
                 f"({len(val_frames) / n_frames:.0%} of the input)")
    n_train = len(train_frames)
    del frames

    # ---- energy reference -------------------------------------------------
    # GPUMD stores a per-element reference (``energy_reference``) and the net
    # learns the residual.  The LEGACY format that gpumd-wpe reads has no such
    # field, so a model bound for WPE must keep it at zero and let the single
    # global bias ``b1`` carry the whole offset.
    #   energy_reference auto|zero      (default auto)
    er_mode = str(cfg.get("energy_reference_mode", "auto")).lower()
    if er_mode == "zero":
        ref = np.zeros(len(cfg["type_names"]))
        _log("energy_reference: forced to 0 (WPE/legacy-compatible); the "
             "global b1 absorbs the offset")
    elif er_mode == "auto":
        ref = compute_energy_reference(train_frames, cfg["type_names"])
        _log("energy_reference (eV/atom): " + "  ".join(
            f"{t}={v:+.4f}" for t, v in zip(cfg["type_names"], ref)))
    else:
        ref = np.asarray([float(x) for x in er_mode.split(",")])
        if ref.size != len(cfg["type_names"]):
            raise ValueError(
                f"energy_reference takes {len(cfg['type_names'])} values, "
                f"got {ref.size}")
        _log("energy_reference (from nep.in): " + "  ".join(
            f"{t}={v:+.4f}" for t, v in zip(cfg["type_names"], ref)))

    if export_legacy and np.any(np.abs(ref) > 1e-8):
        raise ValueError(
            "export_legacy needs a zero energy_reference — the legacy file "
            "has no field for a per-element offset and would silently change "
            "every energy.  Put 'energy_reference 0' in nep.in (or drop "
            "--export-legacy).")

    t0 = time.time()
    # Let the two splits share the preprocessing pool. Each structure is
    # wrapped and filtered individually, with no cross-frame statistics.
    structs = training_structures(train_frames + (val_frames or []), cfg, neighbor_mode)
    structs_val = structs[n_train:] if val_frames else None
    if structs_val:
        del structs[n_train:]
    _log(f"neighbor lists ({neighbor_mode}): {_timed(t0)}")
    max_nn_r, max_nn_a = compute_max_neighbors(structs)
    if structs_val:
        vr, va = compute_max_neighbors(structs_val)
        max_nn_r, max_nn_a = max(max_nn_r, vr), max(max_nn_a, va)

    auxiliary_structs = ([s.copy() for s in structs] if physics_cuda and dt == torch.float32
                         and neighbor_mode == "compact" and not cfg["charge_mode"] else None)
    ion_structs = ([s.copy() for s in structs] if ion_options is not None
                   and ion_options.get("response")
                   and dev.type == "cuda" and dt == torch.float32
                   and neighbor_mode == "compact" and accelerator != "eager"
                   and backend == "auto" else None)
    store = QNEPDataStore(structs, dev, dt, cfg, neighbor_mode=neighbor_mode)
    store_val = (QNEPDataStore(structs_val, dev, dt, cfg,
                               neighbor_mode=neighbor_mode) if structs_val else None)
    if cfg["charge_mode"]:
        _log(f"           {store.max_nk} k-vectors/cell, "
             f"{len(store.ktab_cache.tables)} distinct cells")

    # ---- model -----------------------------------------------------------
    ckpt_path = os.path.join(output_dir, "checkpoint.pt")
    resumed = ck is not None
    if resumed and ((ck.get("pes_state") is None) != (pes_options is None)):
        raise ValueError("cannot change PES enablement on restart")

    signature = _restart_signature(n_frames, valid_ratio, len(val_frames) if valid_file is not None else None, cfg)
    if resumed and "signature" in ck and ck["signature"] != signature:
        raise ValueError("restart requires the same dataset, split, model and element order")
    model = _initial_model(cfg, dev, dt, ref, ck, finetune_from)
    model.physics_cached_derivatives = physics_cuda or (dev.type == "cuda" and dt == torch.float64)
    model.physics_fp32 = pes_options is not None and dt == torch.float32
    start_epoch = 0
    if resumed:
        start_epoch = int(ck.get("epoch", 0))
        run_seed = ck.get("run_seed", run_seed)
        _log(f"resume : {ckpt_path} (epoch {start_epoch})")
    elif finetune_from:
        _log(f"finetune from {finetune_from}")

    # GPUMD-consistent initialisation (Fan's recommendation).  This does two
    # coupled things, and they must be done together:
    #   * every network / descriptor coefficient is drawn uniform(-1, 1) —
    #     the SNES ``mu`` init GPUMD starts from;
    #   * q_scaler is computed with c = 1, i.e. BEFORE those large
    #     coefficients shape the descriptors, exactly like GPUMD's gen-0.
    # Doing only one of the two leaves the descriptors and the scaler
    # inconsistent, which is what "the normalisation looks nothing like
    # GPUMD's" refers to.
    # NOTE: the uniform re-init overrides ``charge_init``; with qNEP that is
    # intentional here — GPUMD's own charge head also starts at O(1) and it
    # breaks the q=0 symmetry by re-running with flip_charge instead.
    use_gpumd_q_scaler = bool(cfg.get("use_gpumd_qscaler", False))
    if use_gpumd_q_scaler and not (resumed or finetune_from):
        from torchnep.model import gpumd_init_parameters
        gpumd_init_parameters(model)
        # gpumd_init_parameters only knows NEPModel's (T,) w1; a qNEP net has
        # a (2, T) output — energy in row 0, charge in row 1 — so it is
        # re-drawn here to keep the qNEP layout consistent.
        for net in model.fitting_nets:
            nn.init.uniform_(net.w1, -1.0, 1.0)
        _log("         use_gpumd_qscaler: weights re-init uniform(-1,1), "
             "q_scaler uses c=1")
    _log(f"         dim={model.dim}, "
         f"{sum(p.numel() for p in model.parameters() if p.requires_grad)} "
         f"trainable params, arch params={model.num_qnep_parameters()}")

    s1, s2 = _stage_overrides(cfg)
    batch_s1 = min(s1["batch"], n_train)
    batch_s2 = min(s2["batch"], n_train)
    compilation = None
    if pes_options is None and ion_options is None and (accelerator == "cuda" or (accelerator == "auto" and dev.type == "cuda" and backend == "auto")):
        from .fast import precompile, prepare, StepGraph, ValidationGraph, evaluate
        try:
            compilation = precompile(model, store, store_val, max(batch_s1, batch_s2))
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            if accelerator == "cuda":
                raise
            _log(f"Using streaming training ({exc})")

    requested_backend = backend
    backend = backend if backend != "auto" else (
        "mulsum" if dev.type == "cuda" else "loop")

    # NOTE: torch.compile is deliberately NOT used here.  Measured on this
    # shape it is a loss either way: compiling the two hot TorchNEP ops makes a
    # 40-epoch run 2m38s instead of 1m10s (recompiles per batch ``N``), and
    # compiling the whole forward is worse still because the Ewald reads
    # per-structure sizes with ``int(tensor)``, which becomes a value guard.
    # See bench/RESULTS.md before re-attempting it.
    # ---- q_scaler (GPUMD's 1/(max-min) descriptor normalisation) ---------
    if resumed and "q_scaler" in ck:
        with torch.no_grad():
            model.q_scaler.copy_(ck["q_scaler"].to(dev, dt))
    elif not finetune_from:
        t0 = time.time()
        q_min, q_max = compute_q_scaler(model, store, batch_size=64,
                                        backend=backend,
                                        gpumd_init=use_gpumd_q_scaler)
        with torch.no_grad():
            model.q_scaler.copy_(1.0 / (q_max - q_min).clamp(min=1e-10))
        _log(f"q_scaler: {_timed(t0)}  range "
             f"[{float(model.q_scaler.min()):.2e}, "
             f"{float(model.q_scaler.max()):.2e}]")

    # ---- optimiser -------------------------------------------------------
    skip = ("b1", "sqrt_epsilon_inf")
    named = [(n, p) for n, p in model.named_parameters()
             if p.requires_grad and not n.endswith(skip)]
    optim = _make_optimizer(named, s1["lr"], s1["weight_decay"])
    if resumed and "optimizer" in ck:
        optim.load_state_dict(ck["optimizer"])

    epochs = int(cfg["num_epochs"])
    if "_generation" in cfg and "num_epochs" not in cfg["_explicit"]:
        # GPUMD-style "generation N": one SNES generation is one parameter
        # update, which is exactly one optimiser step here.  Translate the
        # requested number of *steps* into epochs.
        steps_per_epoch = max(1, math.ceil(n_train / batch_s1))
        epochs = max(1, math.ceil(int(cfg["_generation"]) / steps_per_epoch))
        _log(f"epochs : {epochs} "
             f"({int(cfg['_generation'])} generation = "
             f"{int(cfg['_generation'])} optimiser steps at "
             f"{steps_per_epoch} step/epoch)")
    stage2 = bool(cfg.get("stage2"))
    start2 = int(cfg.get("start_stage2") or int(0.5 * epochs)) if stage2 else epochs
    stop_lr = float(cfg.get("stop_lr", 1e-6))
    patience = int(cfg.get("scheduler_patience", 15))
    factor = float(cfg.get("scheduler_factor", 0.7))
    max_gn = float(cfg.get("max_grad_norm", 10.0))
    lambda_q = float(cfg.get("lambda_q", 0.1))
    interval = max(1, int(cfg.get("output_interval", 1)))

    # ``loss.out`` uses the 6-column layout that plt_train.py labels
    # "torchnep":  epoch, loss, rmse_e, rmse_f, rmse_v[, rmse_q].
    # The full GPUMD 14-column table (with L1/L2 and the *_test block) goes to
    # ``loss_gpumd.out`` for the GPUMD-era plotting scripts.
    loss_path = os.path.join(output_dir, "loss.out")
    loss_gpumd_path = os.path.join(output_dir, "loss_gpumd.out")
    if not resumed:
        with open(loss_path, "w") as f:
            f.write("# epoch loss rmse_e rmse_f rmse_v rmse_q\n")
        with open(loss_gpumd_path, "w") as f:
            f.write("# format_version 1\n")
            f.write("# columns generation total L1 L2 rmse_energy_train "
                    "rmse_force_train rmse_virial_train rmse_charge_train "
                    "rmse_bec_train rmse_energy_test rmse_force_test "
                    "rmse_virial_test rmse_charge_test rmse_bec_test\n")

    best, best_epoch, bad = (ck.get("best", float("inf")), ck.get("best_epoch", -1), ck.get("bad", 0)) if resumed else (float("inf"), -1, 0)
    start2 = ck.get("start2", start2) if resumed else start2
    stage = ck.get("stage", 2 if stage2 and start_epoch > start2 else 1) if resumed else 1
    batch_size = batch_s2 if stage == 2 else batch_s1
    lambdas = dict(s2 if stage == 2 else s1, lambda_q=lambda_q)
    history: List[dict] = []
    budget = cfg.get("time_budget")

    # Energy offset: solve b1 exactly on the training set before the first
    # step, so the network never sees a huge constant energy residual.
    if not resumed:
        b1_fit = _solve_b1(model, store, batch_size=max(batch_s1, 16))
        with torch.no_grad():
            model.b1.add_(b1_fit)
        _log(f"b1     : initial energy offset {model.b1.item():+.6f} eV/atom")

    physics = None
    if pes_options is not None:
        from .physics import Physics
        calibration_stage = pes_options.get("calibration_weights", "stage1")
        if calibration_stage == "stage2" and not stage2:
            raise ValueError("stage2 calibration requires stage2")
        cal_lambdas = dict(s2 if calibration_stage == "stage2" else s1, lambda_q=lambda_q)
        native_l0 = None
        if not resumed and not pes_options.get("directed_config"):
            native_l0 = _evaluate(model, store, batch_size, list(range(n_train)), cfg, cal_lambdas, backend)["loss"]
        stage1_epochs = min(start2, epochs) if stage2 else epochs
        total_steps = stage1_epochs * math.ceil(n_train / batch_s1) + (epochs - stage1_epochs) * math.ceil(n_train / batch_s2)
        physics = Physics(pes_config, pes_options, model, store, store_val, backend,
                          total_steps, stage,
                          ck.get("pes_state") if resumed else None, native_l0, fused=physics_cuda)
        if auxiliary_structs is not None:
            physics.prepare_geometry(auxiliary_structs, cfg, _log)
    ion = None
    ion_val = None
    if ion_validation_spec is not None:
        from .ion_loss import validation_response
        ion_val = validation_response(ion_config, ion_validation_spec, cfg, model, store_val, backend, neighbor_mode)
    if ion_options is not None:
        from .ion_loss import IonLoss
        if model.model_name == "nep" and (ion_weights["lr"] or ion_weights["lr_ii"] or
                                          set(ion_options.get("log_only", [])) & {"lr_oh", "lr_ii"}):
            _log("warning: NEP long-range response is physically zero beyond its cutoff")
        ion = IonLoss(ion_config, ion_options, train_frames, cfg, model, store, backend, neighbor_mode,
                      step=ck.get("ion_step", 0) if resumed else 0,
                      use_cuda=accelerator != "eager" and requested_backend == "auto",
                      batch_size=max(batch_s1, batch_s2), native_structures=ion_structs)
        ion_structs = None
        if resumed and ck.get("ion_config") == ion_options and ck.get("ion_calibration") != ion.calibration:
            raise ValueError("ion response calibration changed on restart")
        for number, stage_weights in ((1, s1), (2, s2)):
            effective = {k: v * stage_weights["lambda_e" if k == "iso" else "lambda_f"]
                         for k, v in ion_weights.items()}
            _log(f"ion stage {number}: configured {ion_weights}; effective {effective}")
            if any(ion_weights[k] and not effective[k] for k in ion_weights):
                _log(f"warning: ion stage {number} has zero base loss weight")
    def ion_checkpoint():
        if ion is not None:
            return {"ion_config": ion_options, "ion_step": ion.step, "ion_calibration": ion.calibration}
        if resumed and "ion_step" in ck:
            return {"ion_config": None, "ion_step": ck["ion_step"], "ion_calibration": None}
        return {}

    auxiliary_structs = None

    if start_epoch >= epochs:
        _log("checkpoint already reached the requested epoch; no training performed")
        return {"model": model.model_name, "epochs_run": start_epoch, "run_seed": run_seed}

    _log("-" * 78)
    _log(f"stage 1: {start2} epochs | lr {s1['lr']:g} | batch {batch_s1} | "
         f"lambda_e {s1['lambda_e']:g} lambda_f {s1['lambda_f']:g} "
         f"lambda_v {s1['lambda_v']:g}")
    if stage2:
        _log(f"stage 2: epochs {start2}-{epochs} | lr {s2['lr']:g} | "
             f"batch {batch_s2} | lambda_e {s2['lambda_e']:g} "
             f"lambda_f {s2['lambda_f']:g} lambda_v {s2['lambda_v']:g}")
    if budget:
        _log(f"time budget: {budget / 60:.0f} min "
             f"(epoch count is clamped after the first epoch)")
    _log("-" * 78)

    # Validate every ``valid_interval`` epochs.  A pass over the held-out set
    # costs ~12% of an epoch at 46/409 frames, and the best checkpoint only
    # needs to be resolved to that granularity, so ``valid_interval 5`` buys
    # ~10% wall time for a slightly coarser best-epoch.  The loss.out "test"
    # columns then repeat the last measured values (the epoch column says
    # which ones are real).
    valid_interval = max(1, int(cfg.get("valid_interval", 1)))
    last_val: Optional[Dict[str, float]] = None
    if valid_interval > 1:
        _log(f"validation: every {valid_interval} epochs")

    tw = cfg.get("type_weight")
    tw_t = torch.tensor(tw, dtype=dt, device=dev) if tw else None

    cache = val_cache = graph = validate = None
    if ion is not None and ion.graph_ready and physics is None:
        from .fast import StepGraph, evaluate
        try:
            with torch.cuda.device(dev):
                cache = ion.native_geometry
                graph = StepGraph(cache, batch_size, lambdas, tw_t, max_gn, optim=optim, ion=ion)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            _log(f"Using streaming ion training ({exc})")
            model.zero_grad(set_to_none=True)
            cache = graph = None
    if compilation is not None:
        t0 = time.perf_counter()
        try:
            with torch.cuda.device(dev):
                cache, val_cache = prepare(model, store, store_val, max(batch_s1, batch_s2), compilation)
                graph = StepGraph(cache, batch_size, lambdas, tw_t, max_gn, optim=optim)
                if val_cache is not None and epochs - start_epoch > valid_interval:
                    validate = ValidationGraph(val_cache, batch_size, lambdas, tw_t)
            _log(f"cached CUDA training ready in {time.perf_counter()-t0:.2f} s")
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            if accelerator == "cuda":
                raise
            _log(f"Using streaming training ({exc})")
            model.zero_grad(set_to_none=True)
            cache = val_cache = graph = validate = None

    streaming_geometry = None
    auxiliary_geometry = getattr(physics, "geometry", None)
    if (getattr(ion, "native_geometry", None) is None and graph is None and dev.type == "cuda" and dt == torch.float32
            and neighbor_mode == "compact" and requested_backend == "auto"
            and (auxiliary_geometry is not None or (ion is not None and accelerator != "eager") or (pes_options is None and accelerator == "auto"))):
        try:
            from .fast import batch_runner
            streaming_geometry = batch_runner(model, store, max(batch_s1, batch_s2), auxiliary_geometry)
            _log("streaming CUDA: dynamic fixed-size geometry")
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            _log(f"streaming CUDA geometry unavailable ({exc})")

    validation_attempted = False

    # Serialize exports but overlap disk I/O with the next training step.
    # Bound the queue to one model per name (best and stage transition).
    async_export = graph is not None or physics_cuda or (
        ion is not None and (streaming_geometry is not None or ion.native_geometry is not None))
    writer = ThreadPoolExecutor(max_workers=1) if async_export else None
    pending = {}
    snapshots = {}
    if writer is not None:
        # Buffers (scaler, energy references and geometry constants) never
        # change during training. Copy them once, then transfer just one
        # flat parameter tensor at each improvement.
        export_model = copy.deepcopy(model).cpu()

    def write_snapshot(weights, args):
        torch.nn.utils.vector_to_parameters(weights, export_model.parameters())
        _save_model(export_model, *args)

    def flush_snapshots():
        for name, (weights, args) in snapshots.items():
            if name in pending:
                pending[name].result()
            pending[name] = writer.submit(write_snapshot, weights, args)
        snapshots.clear()

    @torch.no_grad()
    def save_snapshot(name):
        args = (output_dir, max_nn_r, max_nn_a, name, export_legacy)
        if writer is None:
            _save_model(model, *args)
        else:
            snapshots[name] = (torch.nn.utils.parameters_to_vector(model.parameters()).cpu(), args)

    training_start = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        if stage2 and epoch == start2 and stage == 1:
            best, best_epoch, bad = float("inf"), -1, 0
            stage, batch_size = 2, batch_s2
            if physics is not None:
                physics.set_stage(stage)
            lambdas = dict(s2, lambda_q=lambda_q)
            optim = _make_optimizer(named, s2["lr"], s2["weight_decay"])
            _log(f"[epoch {epoch}] >>> stage 2: lr {s2['lr']:g}, "
                 f"batch {batch_s2}, lambda_e {s2['lambda_e']:g}, "
                 f"lambda_f {s2['lambda_f']:g}")
            save_snapshot("nep_stage1.txt")
            if cache is not None:
                # The second graph can require substantially more workspace.
                # Release the previous graph before capturing the new shape.
                graph = None
                try:
                    with torch.cuda.device(dev):
                        graph = StepGraph(cache, batch_size, lambdas, tw_t, max_gn, warmup=False, optim=optim, ion=ion)
                except RuntimeError as exc:
                    if accelerator == "cuda":
                        raise
                    _log(f"Using streaming training for stage 2 ({exc})")
                    model.zero_grad(set_to_none=True)
                    cache = val_cache = validate = None

        t_epoch = time.time()
        rng = np.random.default_rng(run_seed + epoch)
        order = rng.permutation(n_train)
        n_steps = (n_train + batch_size - 1) // batch_size
        nat_batch = int(store._nat.sum())
        if graph is not None:
            t_step0 = time.perf_counter()
            acc, bad_steps = graph.epoch(order, optim, flush_snapshots)
            t_steps = time.perf_counter() - t_step0
        else:
            flush_snapshots()
            chunks = [order[i:i + batch_size] for i in range(0, n_train, batch_size)]
            acc, bad_steps, t_steps = _streaming_epoch(
                model, store, chunks, optim, backend, lambdas, tw_t, max_gn, physics,
                streaming_geometry, ion)

        if bad_steps >= n_steps:
            raise RuntimeError("all training steps had non-finite gradients")
        if bad_steps:
            _log(f"[epoch {epoch + 1}] skipped {bad_steps} step(s) with "
                 f"non-finite gradients")
        # One synchronisation for the whole epoch.
        with torch.no_grad():
            sums = dict(zip(acc, torch.stack(list(acc.values())).tolist()))
            if physics is None:
                model.b1.add_(sums["b1_num"] / max(sums["b1_den"], 1e-30))
            else:
                model.b1.add_(_solve_b1(model, store, batch_size=max(batch_size, 16)))

        rmse_e = math.sqrt(sums["E"] / max(sums["nE"], 1))
        rmse_f = math.sqrt(sums["F"] / max(sums["nF"], 1))
        rmse_v = math.sqrt(sums["V"] / max(sums["nV"], 1))
        rmse_q = math.sqrt(sums["Q"] / max(sums["nQ"], 1))
        train_loss = (lambdas["lambda_e"] * rmse_e**2 + lambdas["lambda_f"] * rmse_f**2
                      + lambdas["lambda_v"] * rmse_v**2 + lambda_q * rmse_q**2)
        q_mag = sums["qmag"] / max(nat_batch, 1)

        do_val = (store_val is not None
                  and ((epoch + 1) % valid_interval == 0 or epoch + 1 == epochs))
        val = None
        if do_val:
            if (not validation_attempted and val_cache is None and (physics is not None or ion is not None)
                    and dev.type == "cuda" and dt == torch.float32 and neighbor_mode == "compact"
                    and accelerator != "eager" and requested_backend == "auto"):
                validation_attempted = True
                try:
                    from .fast import Geometry, ValidationGraph, _check_inputs, cache_bytes, evaluate
                    with torch.cuda.device(dev):
                        _check_inputs(model, store_val, None, batch_size)
                        free, _ = torch.cuda.mem_get_info(dev)
                        reusable = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
                        estimate = cache_bytes(model, store_val, min(batch_size, store_val.n))
                        if estimate + 2 * 2**30 > 0.9 * (free + reusable):
                            raise ValueError("insufficient memory reserved for training scratch")
                        val_cache = Geometry(model, store_val)
                        validate = ValidationGraph(val_cache, batch_size, lambdas, tw_t)
                except (ImportError, OSError, ValueError, RuntimeError) as exc:
                    _log(f"CUDA validation unavailable; using streaming validation ({exc})")
                    val_cache = validate = None
                    if isinstance(exc, torch.cuda.OutOfMemoryError):
                        torch.cuda.empty_cache()
            if validate is not None:
                val = validate(lambdas)
            elif val_cache is not None:
                val = evaluate(val_cache, batch_size, lambdas, tw_t)
            else:
                val = _evaluate(model, store_val, batch_size,
                                list(range(len(store_val.natoms))), cfg, lambdas,
                                backend=backend)
            last_val = val
        # best-checkpoint monitor: validation loss when we validated, else the
        # previous validated value (on an unvalidated epoch there is nothing
        # new to compare, so ``bad`` is not advanced either).
        monitor = (val["loss"] if val else
                   (last_val["loss"] if last_val else train_loss))

        l1, l2 = _regularizers(model, lambdas["weight_decay"])
        shown = val or last_val or {"rmse_e": 0.0, "rmse_f": 0.0,
                                    "rmse_v": 0.0, "rmse_q": 0.0}
        test = shown
        with open(loss_path, "a") as f:
            f.write(f"{epoch + 1:7d} {train_loss:12.6f} {rmse_e:11.6f} "
                    f"{rmse_f:11.6f} {rmse_v:11.6f} {rmse_q:11.6f}\n")
        with open(loss_gpumd_path, "a") as f:
            f.write(f"{epoch + 1:7d} {train_loss:11.6f} {l1:9.3e} {l2:9.3e} "
                    f"{rmse_e:10.6f} {rmse_f:10.6f} {rmse_v:10.6f} "
                    f"{rmse_q:10.6f} {0.0:10.6f} "
                    f"{test['rmse_e']:10.6f} {test['rmse_f']:10.6f} "
                    f"{test['rmse_v']:10.6f} "
                    f"{(shown.get('rmse_q') or 0.0):10.6f} "
                    f"{0.0:10.6f}\n")

        if val is not None or store_val is None:
            if monitor < best:
                best, best_epoch, bad = monitor, epoch + 1, 0
                save_snapshot("nep_best.txt")
            else:
                # patience is expressed in epochs, so one non-improving
                # *validated* epoch counts as ``valid_interval`` epochs
                bad += valid_interval if store_val is not None else 1

        if (epoch + 1) % interval == 0:
            cur = {"loss": train_loss, "rmse_e": rmse_e, "rmse_f": rmse_f,
                   "rmse_v": rmse_v, "rmse_q": rmse_q, "q_mag": q_mag}
            ms_step = (t_steps / max(n_steps, 1)) * 1e3
            _log(f"epoch {epoch + 1:6d} | s{stage} | {_fmt_metrics(cur, model.charge_mode)} | "
                 f"{_timed(t_epoch)} | {ms_step:.3f} ms/step")
            if val is not None:
                _log(f"{'':18s}| val | {_fmt_metrics(val, model.charge_mode)}")
        history.append(dict(epoch=epoch + 1, stage=stage, loss=train_loss,
                            step_ms=t_steps*1000/max(n_steps, 1),
                            epoch_seconds=time.time()-t_epoch,
                            rmse_e=rmse_e, rmse_f=rmse_f, rmse_v=rmse_v,
                            rmse_q=rmse_q,
                            val_loss=(val["loss"] if val else None)))
        if physics is not None:
            history[-1]["physics"] = physics.epoch_metrics()
        if ion is not None:
            history[-1]["ion"] = ion.epoch_metrics()
        if do_val and ion_val is not None:
            history[-1]["ion_validation"] = ion_val.validation_metrics(batch_size)


        # ---- LR plateau schedule ----
        bad = _schedule_lr(optim, cfg, stage, epoch, start2, bad, patience, factor, stop_lr)


        if (epoch + 1) % max(1, checkpoint_interval) == 0:
            _save_checkpoint(ckpt_path, model, optim, epoch + 1, run_seed, best=best, best_epoch=best_epoch, bad=bad, signature=signature, stage=stage, start2=start2,
                             **({"pes_state": physics.state_dict()} if physics else {}),
                             **ion_checkpoint())

        if (val is not None or store_val is None) and cfg.get("early_stop") and epoch + 1 - best_epoch >= int(cfg["early_stop"]):
            _log(f"[epoch {epoch + 1}] early stop after "
                 f"{epoch + 1 - best_epoch} epochs without improvement")
            epochs = epoch + 1
            break

        # ---- wall-clock budget ----
        if budget:
            spent = time.time() - t_start
            per_epoch = (time.time() - t_epoch) or 1e-9
            left = budget - spent
            if left <= 1.5 * per_epoch and epoch + 1 < epochs:
                _log(f"[epoch {epoch + 1}] time budget reached")
                epochs = epoch + 1
                break

    if writer is not None:
        flush_snapshots()
        writer.shutdown(wait=True)
        for result in pending.values():
            result.result()
    training_seconds = time.perf_counter() - training_start
    accelerator_used = ("cuda-ion-graph" if graph is not None and ion is not None else
                        "cuda-ion" if getattr(ion, "native_geometry", None) is not None else
                        "cuda-physics" if physics_cuda else
                        "cuda" if graph is not None else
                        "cuda-streaming" if streaming_geometry is not None else "eager")
    del graph, validate
    # ---- finish ----------------------------------------------------------
    _save_model(model, output_dir, max_nn_r, max_nn_a, "nep_final.txt",
                export_legacy)
    if epochs > start_epoch:
        _save_checkpoint(ckpt_path, model, optim, epochs, run_seed, best=best, best_epoch=best_epoch, bad=bad, signature=signature, stage=stage, start2=start2,
                             **({"pes_state": physics.state_dict()} if physics else {}),
                             **ion_checkpoint())
    from .predict import write_parity_files

    def finish(split, dataset, geometry):
        outputs = []
        if geometry is None:
            result = _evaluate(model, dataset, batch_size, list(range(dataset.n)),
                               cfg, lambdas, backend=backend, outputs=outputs)
        else:
            result = evaluate(geometry, batch_size, lambdas, tw_t, outputs=outputs)
        write_parity_files(model, dataset, output_dir, split, lambdas,
                           cached_outputs=outputs)
        return result

    final = finish("train", store, cache)
    final_val = finish("test", store_val, val_cache) if store_val is not None else None

    metrics = dict(final, model=model.model_name, best_monitor=best, best_epoch=best_epoch,
                   accelerator=accelerator_used, training_seconds=training_seconds,
                   epochs_run=epochs, stage2=stage2, n_frames=n_frames,
                   n_atoms=n_atoms, run_seed=run_seed,
                   wall_seconds=round(time.time() - t_start, 1))
    if final_val is not None:
        metrics.update({f"valid_{k}": v for k, v in final_val.items()})
    for name, obj in (("metrics.json", metrics), ("history.json", history),
                      ("config_used.json",
                       {k: v for k, v in cfg.items() if k != "_explicit"})):
        with open(os.path.join(output_dir, name), "w") as f:
            json.dump(obj, f, indent=2, default=str)

    _log("=" * 78)
    _log(f"done in {_timed(t_start)} | best {best:.6f} @ epoch {best_epoch}")
    _log(f"train: {_fmt_metrics(final, model.charge_mode)}")
    if final_val is not None:
        _log(f"valid: {_fmt_metrics(final_val, model.charge_mode)}")
    _log(f"model: {os.path.join(output_dir, 'nep_best.txt')}")
    return metrics


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def _solve_b1(model, store, batch_size: int = 16, return_sums: bool = False) -> float:
    """Weighted mean per-atom energy residual with the current weights.

    ``Etot`` contains ``-b1`` per atom, so adding this value makes the
    training set's energy residual zero-mean — the same optimum GPUMD reaches
    by treating ``b1`` as the energy offset (``gpu_get_energy_shift``).
    """
    num = den = 0.0
    indices = [list(range(start, min(start + batch_size, len(store.natoms))))
               for start in range(0, len(store.natoms), batch_size)]
    batches = iter_collated(store, indices) if store.device.type == "cuda" else (store.collate(idx) for idx in indices)
    for batch in batches:
        out = model.compute_properties_qnep(
            batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
            batch["batch_koff"], need_forces=False, need_virial=False,
            backend="auto")
        na = batch["natoms"].to(store.dtype)
        emf = batch["energy_mask"].to(store.dtype)
        fw = batch["weight"]
        de = (out["Etot"] / na - batch["energy"] / na) * emf
        num += (fw * de).sum()
        den += (fw * emf).sum()
    num, den = torch.stack(tuple(torch.as_tensor(x, device=store.device, dtype=store.dtype) for x in (num, den))).tolist()
    return (num, den) if return_sums else num / max(den, 1e-30)


def _streaming_epoch(model, store, chunks, optim, backend, lambdas, tw_t, max_gn, physics=None,
                     streaming_geometry=None, ion=None):
    """Eager PyTorch path, also used when GPU geometry caching is unavailable."""
    dt, dev = store.dtype, store.device
    lambda_q = lambdas["lambda_q"]
    # Device scalars: every float(tensor) is a full synchronisation, and
    # there is one per loss term per batch — that alone pinned the GPU at
    # ~60% utilisation.  Accumulate on the device and read once per epoch.
    zero = torch.zeros((), dtype=dt, device=dev)
    acc = {k: zero.clone() for k in ("E", "F", "V", "Q", "nE", "nF",
                                     "nV", "nQ", "qmag", "b1_num",
                                     "b1_den")}
    bad_steps = 0
    t_steps = 0.0
    # Prefetch: the CPU half of each collate (gather + pin + k-table
    # assembly) runs one batch ahead in a background thread, overlapping
    # with the GPU compute of the previous batch.  Collating inline cost
    # ~30% of the step wall time.
    native_cache = getattr(ion, "native_geometry", None)
    batches = ion.batches(chunks) if native_cache is not None else iter_collated(store, [ci.tolist() for ci in chunks])
    for ci, batch in zip(chunks, batches):
        t_step0 = time.time()
        before = dict(acc)
        fw = batch["weight"]
        na = batch["natoms"].to(dt)

        cache = streaming_geometry
        dynamic = native_cache if native_cache is not None else (cache.for_batch(store, ci, batch) if cache is not None else None)
        if dynamic is not None:
            ids = (torch.as_tensor(ci, device=dev, dtype=torch.int32) if native_cache is not None
                   else torch.arange(len(ci), device=dev, dtype=torch.int32))
            out = dynamic.forward(ids, virial=store.has_virial)
            out["forces"] = out["forces"].reshape(-1, 3)
            out["q"] = out["q"].reshape(-1)
        else:
            out = model.compute_properties_qnep(
                batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
                batch["batch_koff"], need_forces=store.has_forces,
                need_virial=store.has_virial, backend=backend)

        loss = torch.zeros((), dtype=dt, device=dev)
        # ``batch["has_*"]`` are python bools computed from exactly these
        # masks in the collate, so guarding on them avoids three
        # ``mask.any()`` device synchronisations per step (each one drains
        # the pipeline and cost ~25 ms/step in total here).
        if batch["has_e"]:
            emf = batch["energy_mask"].to(dt)
            de = (out["Etot"] / na - batch["energy"] / na) * emf
            se = (fw * de ** 2).sum()
            ne = emf.sum()
            loss = loss + lambdas["lambda_e"] * (se / ne)
            acc["E"] = acc["E"] + se.detach()
            acc["nE"] = acc["nE"] + ne.detach()
        if store.has_forces and batch["has_f"]:
            fmf = batch["force_mask"].to(dt)
            df = out["forces"] - batch["forces"]
            if tw_t is not None:
                df = df * tw_t[batch["atom_types"]].unsqueeze(-1)
            sf = (fw[batch["struct_idx"]].unsqueeze(-1)
                  * fmf.unsqueeze(-1) * df ** 2).sum()
            nf = fmf.sum()
            loss = loss + lambdas["lambda_f"] * (sf / (3.0 * nf))
            acc["F"] = acc["F"] + (sf / 3.0).detach()
            acc["nF"] = acc["nF"] + nf.detach()
        if store.has_virial and batch["has_v"]:
            vmf = batch["virial_mask"].to(dt)
            if dynamic is not None:
                v_sys = out["v_sys"]
            else:
                v_sys = torch.zeros(batch["num_structures"], 9, dtype=dt,
                                    device=dev)
                v_sys.index_add_(0, batch["struct_idx"], out["virial"])
            dv = ((v_sys[:, _VIRIAL_6] - batch["virial"][:, _VIRIAL_6])
                  / na.unsqueeze(-1)) * vmf.unsqueeze(-1)
            sv = (fw.unsqueeze(-1) * dv ** 2).sum()
            nv = vmf.sum()
            loss = loss + lambdas["lambda_v"] * (sv / (6.0 * nv))
            acc["V"] = acc["V"] + (sv / 6.0).detach()
            acc["nV"] = acc["nV"] + nv.detach()
        q_tot = torch.zeros(batch["num_structures"], dtype=dt, device=dev)
        q_tot.index_add_(0, batch["struct_idx"], out["q"])
        dq = (q_tot - batch["charge"]) / na
        sq = (dq ** 2).sum()
        loss = loss + lambda_q * (sq / batch["num_structures"])
        acc["Q"] = acc["Q"] + sq.detach()
        acc["nQ"] = acc["nQ"] + torch.as_tensor(
            batch["num_structures"], dtype=dt, device=dev)

        if ion is not None:
            loss = loss + ion.loss(ci, batch, out, lambdas["lambda_f"], lambdas["lambda_e"])
        optim.zero_grad(set_to_none=True)
        if physics is None:
            loss.backward()
        else:
            physics.backward(loss)
        params = [p for group in optim.param_groups for p in group["params"]]
        if max_gn > 0:
            gn = torch.nn.utils.clip_grad_norm_(params, max_gn)
        else:
            gn = torch.sqrt(sum((p.grad.norm() ** 2
                                 for p in params if p.grad is not None),
                                start=torch.zeros((), device=dev)))
        # Non-finite guard: a single bad batch (a structure with an
        # unlucky neighbour list) can put NaNs into the weights and the
        # run never recovers.  Skip the step instead — same policy as
        # torchnep's own trainer.
        if torch.isfinite(gn):
            optim.step()
        else:
            bad_steps += 1
            acc = before
            continue

        if physics is not None:
            physics.success()
        if ion is not None:
            ion.success()

        # Shared energy bias: GPUMD fits b1 as the energy offset
        # (``report_error``: b1 += energy_shift).  Etot contains -b1, so
        # b1 must INCREASE when the prediction is too high; accumulated
        # here, applied once per epoch below.
        if batch["has_e"]:
            with torch.no_grad():
                emf_b = batch["energy_mask"].to(dt)
                de0 = (out["Etot"] / na - batch["energy"] / na)
                acc["b1_num"] = acc["b1_num"] + (fw * de0 * emf_b).sum().detach()
                acc["b1_den"] = acc["b1_den"] + (fw * emf_b).sum().detach()
        acc["qmag"] = acc["qmag"] + out["q"].abs().sum().detach()
        t_steps += time.time() - t_step0

    if bad_steps == len(chunks):
        raise RuntimeError("all training steps had non-finite gradients")
    return acc, bad_steps, t_steps


def _regularizers(model, weight_decay: float):
    """GPUMD's L1 / L2 columns of ``loss.out`` (per-parameter means)."""
    if not weight_decay:
        return 0.0, 0.0
    parameters = [p.detach() for p in model.parameters() if p.requires_grad]
    n = sum(p.numel() for p in parameters)
    if n == 0:
        return 0.0, 0.0
    if parameters[0].is_cuda:
        # Only used for logging. A single flat reduction avoids two kernel
        # launches per parameter (and more for each additional species).
        flat = torch.cat([p.reshape(-1) for p in parameters])
        s1, s2 = torch.stack((flat.abs().sum(), flat.square().sum())).tolist()
        return weight_decay * s1 / n, weight_decay * (s2 / n) ** 0.5
    # Keep the original per-tensor reductions on the CPU.
    totals = torch.stack([x for p in parameters for x in (p.abs().sum(), p.square().sum())])
    values = totals.tolist()
    s1, s2 = sum(values[::2]), sum(values[1::2])
    return weight_decay * s1 / n, weight_decay * (s2 / n) ** 0.5


def named_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def _make_optimizer(named, lr, weight_decay):
    params = [p for _, p in named]
    kwargs = dict(lr=lr, weight_decay=weight_decay)
    if params and params[0].device.type == "cuda":
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(params, **kwargs)


def _save_model(model, out_dir, nn_r, nn_a, name, legacy=False):
    def write(filename, save):
        # Replace a completed file atomically. Truncating a previous best
        # while it is still being flushed can stall the next training step.
        path = os.path.join(out_dir, filename)
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            temp_path = os.path.join(tmp, filename)
            save(temp_path, nn_r, nn_a)
            os.replace(temp_path, path)

    write(name, model.save_qnep_txt)
    if legacy:
        # gpumd-wpe only reads the old ``nep4_charge2`` layout.  Both engines
        # then agree to the last digit (verified on a 320-atom frame); the
        # conversion is exact as long as energy_reference is zero, which the
        # trainer forces whenever it is asked for a WPE-bound run.
        stem = name[:-4] if name.endswith(".txt") else name
        write(stem + "_legacy.txt", model.save_qnep_legacy)


def _initial_model(cfg, dev, dt, ref, checkpoint, finetune_from):
    """Apply new training defaults only when the source has no prior settings."""
    factor = "typewise_cutoff_zbl_factor"
    initial = None
    if checkpoint is not None:
        state = checkpoint["model"]
        source = checkpoint.get("zbl_settings")
        if source is None:
            # Older checkpoints only stored ZBL buffers. Their numeric cutoff
            # still comes from the original nep.in when ZBL was enabled.
            source = {}
            if "atomic_numbers" in state:
                source["zbl"] = cfg.get("zbl")
                if "zbl_rc_inner_per_type" in state:
                    source[factor] = cfg.get(factor)
        if "zbl_flexible" in state:
            source = dict(source, zbl_flexible=state["zbl_flexible"].tolist())
    elif finetune_from:
        from .model import load_qnep_txt
        initial = load_qnep_txt(finetune_from, dtype=dt)
        if initial.charge_mode != cfg["charge_mode"] or initial.type_names != cfg["type_names"]:
            raise ValueError("finetune model and element order must match nep.in")
        source = initial.config
    else:
        source = None
    if source is not None:
        explicit = cfg["_explicit"]
        if not explicit.intersection(("zbl", factor)):
            for key in ("zbl", factor, "zbl_flexible"):
                cfg.pop(key, None)
                if source.get(key) is not None:
                    cfg[key] = source[key]
        elif checkpoint is not None and factor not in explicit and source.get(factor) is None:
            # A legacy nep.in with only a numeric zbl used a uniform cutoff.
            cfg.pop(factor, None)
        if checkpoint is not None and "zbl_settings" in checkpoint:
            if any(cfg.get(k) != source.get(k) for k in ("zbl", factor)):
                raise ValueError("restart requires the same ZBL settings as the checkpoint")

    model = QNEPModel(cfg).to(dev).to(dt)
    with torch.no_grad():
        model.energy_reference.copy_(torch.tensor(ref, dtype=dt, device=dev))
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
    elif initial is not None:
        # Keep the new model's ZBL tables when fine-tuning with explicit overrides.
        model.load_state_dict({k: v for k, v in initial.state_dict().items()
                               if not k.startswith("zbl_") and k != "atomic_numbers"}, strict=False)
    return model


def _save_checkpoint(path, model, optim, epoch, run_seed, **state):
    torch.save({"model": model.state_dict(),
                "zbl_settings": {"zbl": model.zbl,
                                 "typewise_cutoff_zbl_factor": getattr(model, "zbl_typewise_factor", None)},
                "optimizer": optim.state_dict() if optim else None,
                "epoch": epoch, "run_seed": run_seed,
                "q_scaler": model.q_scaler.detach().cpu(), **state}, path)
