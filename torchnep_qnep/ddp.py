"""Data-parallel (multi-GPU) training for the qNEP model.

Each rank owns a shard of the training set (``structures[rank::world_size]``)
and runs the usual optimiser step on its own GPU; gradients are all-reduced by
:class:`torch.nn.parallel.DistributedDataParallel`.  This is *data* parallel,
so it buys throughput (more frames per second) rather than a larger model —
the intended use is to fit more optimiser steps into a fixed wall-clock budget.

Two things make this work with the qNEP model specifically:

* **The compute has to live in ``forward``.**  DDP arms its gradient
  all-reduce inside ``DistributedDataParallel.forward``; calling
  ``model.compute_properties_qnep(...)`` directly would never reach the
  reducer and every rank would silently keep its own gradient.  The
  :class:`_QNEPDDPModule` shim (the same idea as TorchNEP's ``_NEPDDPShim``)
  exists only to put the call on the DDP path.
* **No unused parameters.**  ``sqrt_epsilon_inf`` is frozen in
  :class:`~torchnep_qnep.model.QNEPModel`, so every trainable parameter
  reaches the loss on every step and DDP can run with
  ``find_unused_parameters=False`` (the ``True`` fallback makes DDP walk the
  whole autograd graph every iteration, which cost ~8% of the step here).

Correctness is checked by comparing a 2-rank run against a single-GPU run:
the epoch losses agree to float32 round-off in ``tests/test_ddp.py``.

Launch either through ``torchrun`` or with ``--device 0,1``, which spawns the
ranks for you::

    python -m torchnep_qnep --data train.xyz --config nep.in \\
        --output out --device 0,1

    # equivalently
    torchrun --nproc_per_node=2 -m torchnep_qnep --data train.xyz ...
"""

from __future__ import annotations

import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from torchnep.train import compute_max_neighbors, iter_collated
from .data import QNEPDataStore, compute_energy_reference, read_qnep_xyz, training_structures
from .model import QNEPModel
from .parse import describe, parse_qnep_in

__all__ = ["train_qnep_ddp", "launch_ddp"]

_VIRIAL_6 = [0, 4, 8, 1, 5, 6]


class _QNEPDDPModule(nn.Module):
    """Shim whose ``forward`` runs the qNEP compute, so DDP sees it."""

    def __init__(self, model: QNEPModel):
        super().__init__()
        self.model = model

    def forward(self, batch, need_forces: bool, need_virial: bool):
        return self.model.compute_properties_qnep(
            batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
            batch["batch_koff"], need_forces=need_forces,
            need_virial=need_virial)


def _log(msg: str = "", rank: int = 0) -> None:
    if rank == 0:
        print(msg, flush=True)


def _shard_indices(n: int, rank: int, world: int) -> List[int]:
    return list(range(rank, n, world))


def _broadcast_config(cfg: Optional[dict], path: str, rank: int) -> dict:
    """Parse on rank 0 and hand the dict to the other ranks."""
    if rank == 0:
        cfg = parse_qnep_in(path)
        assert cfg is not None
        dist.broadcast_object_list([cfg], src=0)
        return cfg
    box = [None]
    dist.broadcast_object_list(box, src=0)
    assert box[0] is not None
    return box[0]


@torch.no_grad()
def _local_q_scaler(model, store, batch_size: int, backend: str):
    """min/max of the descriptor components over this rank's shard only."""
    import torch as _t
    q_min = _t.full((model.dim,), float("inf"), dtype=store.dtype,
                    device=store.device)
    q_max = _t.full((model.dim,), float("-inf"), dtype=store.dtype,
                    device=store.device)
    from torchnep import ops
    for start in range(0, store.n, batch_size):
        idx = list(range(start, min(start + batch_size, store.n)))
        batch = store.collate(idx)
        q = ops.compute_descriptors_cached(
            batch["fk_rad"], batch["fk_ang"], batch["blm"],
            batch["pair_i_rad"], batch["pair_j_rad"],
            batch["pair_i_ang"], batch["pair_j_ang"], batch["atom_types"],
            batch["N"], model.c_param_2, model.c_param_3,
            model.n_max_radial, model.n_max_angular, model.l_max_3b,
            model.has_q_222, model.has_q_1111, model.has_q_112,
            model.num_lm, model._c3b, model._c4b, model._c5b, model._c4b2,
            store.dtype, store.device, backend=backend,
            has_q_123=model.has_q_123, has_q_233=model.has_q_233,
            has_q_134=model.has_q_134)
        q_min = _t.minimum(q_min, q.min(0).values)
        q_max = _t.maximum(q_max, q.max(0).values)
    return q_min, q_max


def _save(raw, out_dir, nn_r, nn_a, name, legacy):
    """``nep_best.txt`` plus, next to it, the gpumd-wpe ``*_legacy.txt``."""
    raw.save_qnep_txt(os.path.join(out_dir, name), nn_r, nn_a)
    if legacy:
        stem = name[:-4] if name.endswith(".txt") else name
        raw.save_qnep_legacy(os.path.join(out_dir, stem + "_legacy.txt"),
                             nn_r, nn_a)


def train_qnep_ddp(config_file: str = "nep.in",
                   data_file: str = "train.xyz",
                   valid_file: Optional[str] = None,
                   valid_ratio: Optional[float] = None,
                   output_dir: str = "output",
                   run_seed: Optional[int] = None,
                   restart: bool = False,
                   finetune_from: Optional[str] = None,
                   neighbor_mode: str = "compact",
                   dtype: str = "float32",
                   checkpoint_interval: int = 25,
                   time_budget: Optional[float] = None,
                   energy_key: str = "energy",
                   export_legacy: Optional[bool] = None,
                   **overrides) -> Optional[dict]:
    """One data-parallel training run — call once per rank (torchrun does it).

    Only rank 0 writes to ``output_dir``.  Returns the metrics dict on rank 0
    and ``None`` elsewhere.  ``export_legacy`` mirrors
    :func:`torchnep_qnep.train.train_qnep`: ``None`` means "on for zero-reference qnep2".
    """
    from .train import _ion_options
    if _ion_options(overrides.pop("ion_config", None)) is not None:
        raise ValueError("ion training requires a single process")
    if overrides.get("pes_config") is not None:
        raise ValueError("PES training requires a single process")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))

    dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend, rank=rank, world_size=world,
                                device_id=dev if dev.type == "cuda" else None)
    dt = torch.float64 if dtype == "float64" else torch.float32

    from .train import _load_checkpoint
    ck = _load_checkpoint(output_dir, restart)
    if ck is not None and ck.get("ion_config") is not None:
        raise ValueError("cannot resume an ion checkpoint with DDP")
    if ck is not None and ck.get("pes_state") is not None:
        raise ValueError("cannot resume a PES checkpoint with DDP")
    if ck is not None:
        run_seed = ck.get("run_seed", run_seed)
    if run_seed is None:
        box = [int(np.random.default_rng().integers(1, 2 ** 31 - 1))]
        dist.broadcast_object_list(box, src=0)
        run_seed = box[0]
    else:
        dist.broadcast_object_list([run_seed], src=0)
    torch.manual_seed(run_seed)
    t_start = time.time()

    cfg = _broadcast_config(None, config_file, rank)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if cfg.get("accuracy_config") is not None:
        raise ValueError("accuracy experiments require single-device training")
    if cfg.get("descriptor_standardize", 0) or cfg.get("radial_orthogonal", 0):
        raise ValueError("initialization options require single-device training")
    if time_budget is not None:
        cfg["time_budget"] = float(time_budget)
    if export_legacy is None:
        export_legacy = (cfg.get("charge_mode") == 2 and
                         cfg.get("energy_reference_mode") == "zero")
    if export_legacy and cfg["charge_mode"] != 2:
        raise ValueError("export_legacy needs model qnep2")
    # keep the input nep.in next to the outputs (see train_qnep)
    if rank == 0:
        target = os.path.join(output_dir, "nep.in")
        if os.path.abspath(config_file) != os.path.abspath(target):
            try:
                import shutil
                shutil.copyfile(config_file, target)
            except OSError:
                pass
    if rank == 0:
        _log("qNEP trainer — data parallel (DDP)")
        _log("=" * 78)
        _log(f"ranks  : {world}")
        _log(f"model  : {describe(cfg)}")

    os.makedirs(output_dir, exist_ok=True)

    # ---- data (every rank parses the file; only its shard is preprocessed) --
    frames = read_qnep_xyz(data_file, energy_key=energy_key)
    n_frames, n_atoms = len(frames), sum(f["natoms"] for f in frames)
    if valid_file is not None:
        train_all = frames
        val_frames = read_qnep_xyz(valid_file, energy_key=energy_key)
    else:
        from .train import _split_indices
        keep, held = _split_indices(n_frames, valid_ratio, run_seed)
        train_all = [frames[i] for i in keep]
        val_frames = [frames[i] for i in held] if held else None
    del frames

    my_train = [train_all[i] for i in _shard_indices(len(train_all), rank, world)]
    n_train_all = len(train_all)
    er_mode = str(cfg.get("energy_reference_mode", "auto")).lower()
    if er_mode == "zero":
        # 'energy_reference 0' in nep.in means "let b1 absorb the offset".
        # (Reading the file itself here bypassed that, so the "WPE-compatible"
        # setting was silently ignored on the multi-GPU path.)
        ref = np.zeros(len(cfg["type_names"]))
    elif er_mode == "auto":
        ref = compute_energy_reference(train_all, cfg["type_names"])
    else:
        ref = np.asarray([float(x) for x in er_mode.split(",")])
        if ref.size != cfg["num_types"]:
            raise ValueError("energy_reference needs one number per element")
    if export_legacy and np.any(np.abs(ref) > 1e-8):
        raise ValueError("export_legacy requires energy_reference 0")
    _log(f"data   : {n_frames} frames, {n_atoms} atoms -> "
         f"{len(my_train)}/rank", rank)

    structs = training_structures(my_train, cfg, neighbor_mode)
    # MUST run before QNEPDataStore: StreamDataStore MOVES each frame's pair
    # lists into its own tensors, leaving the dicts without pair_i_rad.
    max_nn_r, max_nn_a = compute_max_neighbors(structs)
    store = QNEPDataStore(structs, dev, dt, cfg, neighbor_mode=neighbor_mode)
    if val_frames:
        vs = training_structures(val_frames, cfg, neighbor_mode)
        vr, va = compute_max_neighbors(vs)
        max_nn_r, max_nn_a = max(max_nn_r, vr), max(max_nn_a, va)
        # validation frames are sharded too; metrics are all-reduced
        val_store = QNEPDataStore(
            [vs[i] for i in _shard_indices(len(vs), rank, world)],
            dev, dt, cfg, neighbor_mode=neighbor_mode)
    else:
        val_store = None
    # The model file's cutoff line needs the GLOBAL neighbor counts (GPUMD
    # uses them as GPU array bounds), so take the max over shards — a rank
    # that happens to own only small cells would otherwise report too few.
    _nn = torch.tensor([max_nn_r, max_nn_a], dtype=torch.int64, device=dev)
    dist.all_reduce(_nn, op=dist.ReduceOp.MAX)
    max_nn_r, max_nn_a = int(_nn[0]), int(_nn[1])

    # ---- model -----------------------------------------------------------
    from .train import _initial_model, _save_checkpoint
    ckpt_path = os.path.join(output_dir, "checkpoint.pt")
    resumed = ck is not None
    from .train import _restart_signature
    signature = _restart_signature(n_frames, valid_ratio, len(val_frames) if valid_file is not None else None, cfg)
    if resumed and "signature" in ck and ck["signature"] != signature:
        raise ValueError("restart requires the same dataset, split, model and element order")
    model = _initial_model(cfg, dev, dt, ref, ck, finetune_from)
    start_epoch = int(ck.get("epoch", 0)) if resumed else 0
    # Every rank must start from identical weights.
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    # Buffers that are not parameters but affect the result.
    dist.broadcast(model.energy_reference, src=0)

    backend = "mulsum" if dev.type == "cuda" else "loop"
    if resumed and "q_scaler" in ck:
        with torch.no_grad():
            model.q_scaler.copy_(ck["q_scaler"].to(dev, dt))
    elif not finetune_from:
        q_min, q_max = _local_q_scaler(model, store, 32, backend)
        dist.all_reduce(q_min, op=dist.ReduceOp.MIN)
        dist.all_reduce(q_max, op=dist.ReduceOp.MAX)
        with torch.no_grad():
            model.q_scaler.copy_(1.0 / (q_max - q_min).clamp(min=1e-10))

    ddp = nn.parallel.DistributedDataParallel(
        _QNEPDDPModule(model), device_ids=[local_rank] if dev.type == "cuda" else None,
        find_unused_parameters=False, broadcast_buffers=False)
    # NOTE: ``static_graph=True`` is NOT usable here.  The Ewald groups the
    # batch by distinct cell, so the number of graph segments changes with the
    # batch (3-4 cells in this dataset); with a "static" graph the reducer
    # then under-counts and the loss drifts (measured 0.2492 -> 0.2508 after
    # 20 epochs).
    raw = ddp.module.model

    # ---- optimizer / schedule (same knobs as the single-GPU trainer) ------
    from .train import _stage_overrides, _make_optimizer, _fmt_metrics, _schedule_lr
    s1, s2 = _stage_overrides(cfg)
    stage2 = bool(cfg.get("stage2"))
    epochs = int(cfg["num_epochs"])
    if start_epoch >= epochs:
        dist.barrier()
        dist.destroy_process_group()
        return {"model": raw.model_name, "epochs_run": start_epoch, "run_seed": run_seed} if rank == 0 else None
    start2 = int(cfg.get("start_stage2") or int(0.5 * epochs)) if stage2 else epochs
    # ``batch`` in nep.in is the GLOBAL batch: the same config must mean the
    # same optimisation problem on 1 or N GPUs.  Each rank therefore takes
    # batch/world frames per step (and the same number of steps per epoch),
    # instead of every rank taking the full batch — which would double the
    # global batch on 2 GPUs, halve the step count per epoch, and silently
    # give a differently-trained model.
    batch_s1 = max(1, min(-(-s1["batch"] // world), len(my_train)))
    batch_s2 = max(1, min(-(-s2["batch"] // world), len(my_train)))
    named = [(n, p) for n, p in raw.named_parameters()
             if p.requires_grad and not n.endswith("b1")]
    optim = _make_optimizer(named, s1["lr"], s1["weight_decay"])
    if resumed and ck.get("optimizer"):
        optim.load_state_dict(ck["optimizer"])
    stop_lr = float(cfg.get("stop_lr", 1e-6))
    patience = int(cfg.get("scheduler_patience", 15))
    factor = float(cfg.get("scheduler_factor", 0.7))
    max_gn = float(cfg.get("max_grad_norm", 10.0))
    lambda_q = float(cfg.get("lambda_q", 0.1))
    interval = max(1, int(cfg.get("output_interval", 1)))
    budget = cfg.get("time_budget")

    start2 = ck.get("start2", start2) if resumed else start2
    stage = ck.get("stage", 2 if stage2 and start_epoch > start2 else 1) if resumed else 1
    batch_size = batch_s2 if stage == 2 else batch_s1
    lambdas = dict(s2 if stage == 2 else s1, lambda_q=lambda_q)
    best, best_epoch, bad = (ck.get("best", float("inf")), ck.get("best_epoch", -1), ck.get("bad", 0)) if resumed else (float("inf"), -1, 0)
    loss_path = os.path.join(output_dir, "loss.out")
    loss_gpumd_path = os.path.join(output_dir, "loss_gpumd.out")
    if rank == 0 and not resumed:
        with open(loss_path, "w") as f:
            f.write("# epoch loss rmse_e rmse_f rmse_v rmse_q\n")
        with open(loss_gpumd_path, "w") as f:
            f.write("# format_version 1\n")
            f.write("# columns generation total L1 L2 rmse_energy_train "
                    "rmse_force_train rmse_virial_train rmse_charge_train "
                    "rmse_bec_train rmse_energy_test rmse_force_test "
                    "rmse_virial_test rmse_charge_test rmse_bec_test\n")
    # Energy offset: solve b1 on this rank's shard, then combine across ranks
    # exactly like the per-epoch update.  Skipping this (as an earlier version
    # did) leaves the network starting from b1 = 0 and costs accuracy.
    if not resumed:
        from .train import _solve_b1
        b1_local, weight_local = _solve_b1(raw, store, batch_size=max(batch_s1, 16), return_sums=True)
        # Combine weighted residual sums across ranks.
        w = torch.tensor([weight_local], dtype=dt, device=dev)
        v = torch.tensor([b1_local], dtype=dt, device=dev)
        dist.all_reduce(v)
        dist.all_reduce(w)
        with torch.no_grad():
            raw.b1.add_(float(v) / max(float(w), 1e-30))
        _log(f"b1     : initial energy offset {raw.b1.item():+.6f} eV/atom", rank)

    _log("-" * 78, rank)
    _log(f"stage 1: {start2} epochs | lr {s1['lr']:g} | "
         f"batch {batch_s1}/rank = {batch_s1 * world} global "
         f"({batch_s1 * world} global)", rank)
    if stage2:
        _log(f"stage 2: epochs {start2}-{epochs} | lr {s2['lr']:g} | "
             f"batch {batch_s2}/rank", rank)

    tw = cfg.get("type_weight")
    tw_t = torch.tensor(tw, dtype=dt, device=dev) if tw else None

    for epoch in range(start_epoch, epochs):
        if stage2 and epoch == start2 and stage == 1:
            best, best_epoch, bad = float("inf"), -1, 0
            stage, batch_size = 2, batch_s2
            lambdas = dict(s2, lambda_q=lambda_q)
            optim = _make_optimizer(named, s2["lr"], s2["weight_decay"])
            if rank == 0:
                _save(model, output_dir, max_nn_r, max_nn_a, "nep_stage1.txt",
                      export_legacy)
            _log(f"[epoch {epoch}] >>> stage 2: lr {s2['lr']:g}, "
                 f"batch {batch_s2}/rank", rank)

        t_epoch = time.time()
        rng = np.random.default_rng(run_seed + epoch)
        order = rng.permutation(len(my_train))
        chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        # Every rank must issue the SAME number of collectives.  The shards
        # differ in length by one frame whenever the frame count is not
        # divisible by the world size (409 frames over 2 ranks -> 205 and 204),
        # so with a small per-rank batch the two ranks get a different batch
        # count (205/2 = 103 vs 204/2 = 102) and the per-step ``all_reduce``
        # of the loss counters desynchronises -- this was the "DDP deadlocks on
        # small batches" mystery: it is a shard-length parity effect, not a
        # batch-size one (batch 32 hides it because 205/16 and 204/16 both
        # round up to 13).  Drop the trailing batch on the longer shard; the
        # dropped frames rotate through the epoch via the permutation.
        n_chunks = torch.tensor([len(chunks)], dtype=torch.int64, device=dev)
        dist.all_reduce(n_chunks, op=dist.ReduceOp.MIN)
        n_chunks = int(n_chunks.item())
        if n_chunks < len(chunks):
            chunks = chunks[:n_chunks]

        zero = torch.zeros((), dtype=dt, device=dev)
        acc = {k: zero.clone() for k in ("E", "F", "V", "Q", "nE", "nF",
                                         "nV", "nQ", "qmag", "b1_num", "b1_den")}
        nat_batch = 0
        bad_steps = 0
        n_steps = 0
        t_steps = 0.0
        # Prefetch the CPU half of the collate one batch ahead (the
        # single-GPU loop does this; without it the collate is fully exposed
        # in every rank's step -- ~15 ms of a ~60 ms step at batch 32/2 GPUs).
        for batch in iter_collated(store, [ci.tolist() for ci in chunks]):
            t_step0 = time.time()
            before = dict(acc)
            fw = batch["weight"]
            na = batch["natoms"].to(dt)
            out = ddp(batch, store.has_forces, store.has_virial)
            # ------------------------------------------------------------------
            # Gradient weighting under data parallelism.
            #
            # DDP sums the per-rank gradients and divides by the world size.
            # If each rank minimised its OWN mean loss, the result would be
            # the unweighted mean over ranks — wrong whenever the shards
            # differ in size, and they do (frames[rank::world_size]).  Scaling
            # each rank's loss by world*n_local/n_global makes the reduced
            # gradient equal that of the global mean, i.e. of the single-GPU
            # trainer.  Four integers per step, so the extra reduce is free.
            # ``batch["has_*"]`` are python bools derived from exactly these
            # masks in the collate, so they avoid a ``mask.any()`` device
            # synchronisation per term per step.
            cnt = torch.zeros(4, dtype=dt, device=dev)
            if batch["has_e"]:
                cnt[0] = batch["energy_mask"].to(dt).sum()
            if store.has_forces and batch["has_f"]:
                cnt[1] = batch["force_mask"].to(dt).sum()
            if store.has_virial and batch["has_v"]:
                cnt[2] = batch["virial_mask"].to(dt).sum()
            cnt[3] = batch["num_structures"]
            dist.all_reduce(cnt)

            def _w(i, local):
                return (float(world) * float(local)
                        / max(float(cnt[i]), 1e-30))

            loss = torch.zeros((), dtype=dt, device=dev)
            if batch["has_e"]:
                emf = batch["energy_mask"].to(dt)
                de = (out["Etot"] / na - batch["energy"] / na) * emf
                se = (fw * de ** 2).sum()
                ne = emf.sum()
                loss = loss + lambdas["lambda_e"] * (se / ne) * _w(0, ne)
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
                loss = loss + lambdas["lambda_f"] * (sf / (3.0 * nf)) * _w(1, nf)
                acc["F"] = acc["F"] + (sf / 3.0).detach()
                acc["nF"] = acc["nF"] + nf.detach()
            if store.has_virial and batch["has_v"]:
                vmf = batch["virial_mask"].to(dt)
                v_sys = torch.zeros(batch["num_structures"], 9, dtype=dt, device=dev)
                v_sys.index_add_(0, batch["struct_idx"], out["virial"])
                dv = ((v_sys[:, _VIRIAL_6] - batch["virial"][:, _VIRIAL_6])
                      / na.unsqueeze(-1)) * vmf.unsqueeze(-1)
                sv = (fw.unsqueeze(-1) * dv ** 2).sum()
                nv = vmf.sum()
                loss = loss + lambdas["lambda_v"] * (sv / (6.0 * nv)) * _w(2, nv)
                acc["V"] = acc["V"] + (sv / 6.0).detach()
                acc["nV"] = acc["nV"] + nv.detach()
            q_tot = torch.zeros(batch["num_structures"], dtype=dt, device=dev)
            q_tot.index_add_(0, batch["struct_idx"], out["q"])
            dq = (q_tot - batch["charge"]) / na
            sq = (dq ** 2).sum()
            nq = batch["num_structures"]
            loss = loss + lambda_q * (sq / nq) * _w(3, nq)
            acc["Q"] = acc["Q"] + sq.detach()
            acc["nQ"] = acc["nQ"] + torch.as_tensor(
                batch["num_structures"], dtype=dt, device=dev)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            if max_gn > 0:
                gn = torch.nn.utils.clip_grad_norm_([p for group in optim.param_groups for p in group["params"]], max_gn)
            else:
                gn = torch.sqrt(sum((p.grad.norm() ** 2 for group in optim.param_groups for p in group["params"]
                                     if p.grad is not None), start=zero))
            finite = torch.isfinite(gn).to(dtype=torch.int32)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if finite.item():
                optim.step()
            else:
                bad_steps += 1
                acc = before
                continue

            if batch["has_e"]:
                with torch.no_grad():
                    emf_b = batch["energy_mask"].to(dt)
                    de0 = (out["Etot"] / na - batch["energy"] / na)
                    acc["b1_num"] = acc["b1_num"] + (fw * de0 * emf_b).sum().detach()
                    acc["b1_den"] = acc["b1_den"] + (fw * emf_b).sum().detach()
            acc["qmag"] = acc["qmag"] + out["q"].abs().sum().detach()
            nat_batch += int(batch["N"])
            n_steps += 1
            t_steps += time.time() - t_step0

        if bad_steps == n_chunks:
            raise RuntimeError("all training steps had non-finite gradients")
        # ---- epoch aggregation across ranks ----
        with torch.no_grad():
            b1_num, b1_den = acc["b1_num"].clone(), acc["b1_den"].clone()
            dist.all_reduce(b1_num)
            dist.all_reduce(b1_den)
            # b1 is not gradient-trained; every rank applies the same
            # (all-reduced) offset so the replicas stay identical.
            if b1_den > 0:
                raw.b1.add_(float(b1_num) / max(float(b1_den), 1e-30))
            keys = ("E", "F", "V", "Q", "nE", "nF", "nV", "nQ", "qmag")
            vec = torch.stack([acc[k] for k in keys])
            dist.all_reduce(vec)
            vals = {k: float(v) for k, v in zip(keys, vec)}
            nat_t = torch.tensor(float(nat_batch), dtype=dt, device=dev)
            dist.all_reduce(nat_t)
        sums = vals
        nat_all = float(nat_t)

        rmse_e = math.sqrt(sums["E"] / max(sums["nE"], 1))
        rmse_f = math.sqrt(sums["F"] / max(sums["nF"], 1))
        rmse_v = math.sqrt(sums["V"] / max(sums["nV"], 1))
        rmse_q = math.sqrt(sums["Q"] / max(sums["nQ"], 1))
        train_loss = (lambdas["lambda_e"] * rmse_e**2 + lambdas["lambda_f"] * rmse_f**2
                      + lambdas["lambda_v"] * rmse_v**2 + lambda_q * rmse_q**2)
        q_mag = sums["qmag"] / max(nat_all, 1)

        val = None
        valid_interval = max(1, int(cfg.get("valid_interval", 1)))
        if val_store is not None and ((epoch + 1) % valid_interval == 0 or epoch + 1 == epochs):
            # Each rank scores its own shard; RMSEs cannot be averaged, so
            # reduce the error SUMS and the label counts, then take the root.
            v_acc = _val_sums(raw, val_store, batch_size, cfg, lambdas)
            keys_v = ("se", "ne", "sf", "nf", "sv", "nv", "sq", "nq",
                      "qmag", "nat")
            vec = torch.tensor([v_acc[k] for k in keys_v], dtype=dt, device=dev)
            dist.all_reduce(vec)
            a = dict(zip(keys_v, (float(x) for x in vec)))
            rmse_e_v = math.sqrt(a["se"] / max(a["ne"], 1))
            rmse_f_v = math.sqrt(a["sf"] / max(a["nf"], 1))
            rmse_v_v = math.sqrt(a["sv"] / max(a["nv"], 1))
            rmse_q_v = math.sqrt(a["sq"] / max(a["nq"], 1))
            val = {"loss": (lambdas["lambda_e"] * rmse_e_v**2
                            + lambdas["lambda_f"] * rmse_f_v**2
                            + lambdas["lambda_v"] * rmse_v_v**2
                            + lambda_q * rmse_q_v**2),
                   "rmse_e": rmse_e_v, "rmse_f": rmse_f_v,
                   "rmse_v": rmse_v_v, "rmse_q": rmse_q_v,
                   "q_mag": a["qmag"] / max(a["nat"], 1)}
        monitor = val["loss"] if val else train_loss

        l1, l2 = _regularizers(raw, lambdas["weight_decay"])
        if rank == 0:
            test = val or {"rmse_e": 0.0, "rmse_f": 0.0, "rmse_v": 0.0}
            with open(loss_path, "a") as f:
                f.write(f"{epoch + 1:7d} {train_loss:12.6f} {rmse_e:11.6f} "
                        f"{rmse_f:11.6f} {rmse_v:11.6f} {rmse_q:11.6f}\n")
            with open(loss_gpumd_path, "a") as f:
                f.write(f"{epoch + 1:7d} {train_loss:11.6f} {l1:9.3e} {l2:9.3e} "
                        f"{rmse_e:10.6f} {rmse_f:10.6f} {rmse_v:10.6f} "
                        f"{rmse_q:10.6f} {0.0:10.6f} "
                        f"{test['rmse_e']:10.6f} {test['rmse_f']:10.6f} "
                        f"{test['rmse_v']:10.6f} {test.get('rmse_q', 0.0):10.6f} {0.0:10.6f}\n")
            if (val is not None or val_store is None) and monitor < best:
                best, best_epoch, bad = monitor, epoch + 1, 0
                _save(raw, output_dir, max_nn_r, max_nn_a, "nep_best.txt",
                      export_legacy)
            elif val is not None or val_store is None:
                bad += valid_interval if val_store is not None else 1
        else:
            # keep the best-model gate in lock-step across ranks
            if (val is not None or val_store is None) and monitor < best:
                best, best_epoch, bad = monitor, epoch + 1, 0
            elif val is not None or val_store is None:
                bad += valid_interval if val_store is not None else 1

        if (epoch + 1) % interval == 0:
            cur = {"loss": train_loss, "rmse_e": rmse_e, "rmse_f": rmse_f,
                   "rmse_v": rmse_v, "rmse_q": rmse_q, "q_mag": q_mag}
            _log(f"epoch {epoch + 1:6d} | s{stage} | {_fmt_metrics(cur, raw.charge_mode)} | "
                 f"{time.time() - t_epoch:.0f}s | "
                 f"{(t_steps / max(n_steps, 1)) * 1e3:.0f} ms/step", rank)
            if val is not None:
                _log(f"{'':18s}| val | {_fmt_metrics(val, raw.charge_mode)}", rank)


        bad = _schedule_lr(optim, cfg, stage, epoch, start2, bad, patience, factor, stop_lr)
        if rank == 0 and (epoch + 1) % max(1, checkpoint_interval) == 0:
            _save_checkpoint(ckpt_path, raw, optim, epoch + 1, run_seed, best=best, best_epoch=best_epoch, bad=bad, signature=signature, stage=stage, start2=start2)
        should_stop = bool((val is not None or val_store is None) and cfg.get("early_stop") and epoch + 1 - best_epoch >= int(cfg["early_stop"]))
        if budget:
            spent = time.time() - t_start
            per_epoch = (time.time() - t_epoch) or 1e-9
            left = budget - spent
            if left <= 1.5 * per_epoch and epoch + 1 < epochs:
                epochs = epoch + 1
        stop = torch.tensor(int(should_stop or epoch + 1 >= epochs), device=dev)
        dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if stop.item():
            epochs = epoch + 1
            break

    metrics = None
    if rank == 0:
        if epochs > start_epoch:
            _save_checkpoint(ckpt_path, raw, optim, epochs, run_seed, best=best, best_epoch=best_epoch, bad=bad, signature=signature, stage=stage, start2=start2)
        _save(raw, output_dir, max_nn_r, max_nn_a, "nep_final.txt",
              export_legacy)
        metrics = {"model": raw.model_name, "epochs_run": epochs, "run_seed": run_seed,
                   "world_size": world, "rmse_e": rmse_e, "rmse_f": rmse_f,
                   "rmse_v": rmse_v,
                   "wall_seconds": round(time.time() - t_start, 1)}
        if val is not None:
            metrics.update({f"valid_{k}": v for k, v in val.items()})
        import json
        with open(os.path.join(output_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        _log("=" * 78)
        _log(f"done in {time.time() - t_start:.0f}s on {world} GPUs")
    dist.barrier()
    dist.destroy_process_group()
    return metrics


def _val_sums(model, store, batch_size: int, cfg: dict, lambdas: dict) -> Dict[str, float]:
    """Error sums (not RMS) over one rank's validation shard."""
    model.eval()
    dtype, dev = store.dtype, store.device
    tw = cfg.get("type_weight")
    tw_t = torch.tensor(tw, dtype=dtype, device=dev) if tw else None
    out = dict(se=0.0, ne=0.0, sf=0.0, nf=0.0, sv=0.0, nv=0.0, sq=0.0, nq=0.0,
               qmag=0.0, nat=0.0)
    with torch.no_grad():
        for start in range(0, len(store.natoms), batch_size):
            idx = list(range(start, min(start + batch_size, len(store.natoms))))
            batch = store.collate(idx)
            r = model.compute_properties_qnep(
                batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
                batch["batch_koff"], need_forces=store.has_forces,
                need_virial=store.has_virial)
            na = batch["natoms"].to(dtype)
            fw = batch["weight"]
            de = r["Etot"] / na - batch["energy"] / na
            out["se"] += float((fw * batch["energy_mask"].to(dtype) * de ** 2).sum())
            out["ne"] += float(batch["energy_mask"].sum())
            if store.has_forces:
                df = r["forces"] - batch["forces"]
                if tw_t is not None:
                    df = df * tw_t[batch["atom_types"]].unsqueeze(-1)
                out["sf"] += float((fw[batch["struct_idx"]].unsqueeze(-1) * batch["force_mask"].to(dtype).unsqueeze(-1) * df ** 2).sum()) / 3.0
                out["nf"] += float(batch["force_mask"].sum())
            if store.has_virial:
                v_sys = torch.zeros(batch["num_structures"], 9, dtype=dtype,
                                    device=dev)
                v_sys.index_add_(0, batch["struct_idx"], r["virial"])
                dv = ((v_sys[:, _VIRIAL_6] - batch["virial"][:, _VIRIAL_6])
                      / na.unsqueeze(-1))
                out["sv"] += float((fw.unsqueeze(-1) * batch["virial_mask"].to(dtype).unsqueeze(-1) * dv ** 2).sum()) / 6.0
                out["nv"] += float(batch["virial_mask"].sum())
            q_tot = torch.zeros(batch["num_structures"], dtype=dtype, device=dev)
            q_tot.index_add_(0, batch["struct_idx"], r["q"])
            dq = (q_tot - batch["charge"]) / na
            out["sq"] += float((dq ** 2).sum())
            out["nq"] += float(batch["num_structures"])
            out["qmag"] += float(r["q"].abs().sum())
            out["nat"] += float(batch["N"])
    model.train()
    return out


def _regularizers(model, weight_decay: float):
    from .train import _regularizers as _r
    return _r(model, weight_decay)


def named_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def launch_ddp(devices: str, argv: List[str]) -> int:
    """Spawn one rank per entry in ``devices`` (e.g. ``"0,1"``)."""
    import subprocess
    import sys

    ids = [d.strip() for d in devices.split(",") if d.strip()]
    if len(ids) < 2:
        raise SystemExit(f"--device {devices!r} selects one GPU; "
                         f"omit it or list two (e.g. 0,1)")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc_per_node={len(ids)}", "--master_port=29371",
           "-m", "torchnep_qnep"] + argv
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    env.setdefault("PYTHONPATH", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return subprocess.call(cmd, env=env)
