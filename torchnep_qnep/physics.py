"""Optional PES and directed training objectives."""
import json
import math
from pathlib import Path


def options(path, dtype, accelerator, valid_ratio, valid_file):
    if path is None:
        return None
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not config.get("enabled", False) or (not config.get("directed_config") and not any(float(config.get("alpha_" + k, d)) != 0 for k, d in (("ang", .5), ("coop", 1.), ("proj", .5)))):
        return None
    if valid_ratio not in (None, 0) or (valid_file is None) != config.get("train_only", False):
        raise ValueError("PES requires an independent validation file or train_only=true; random splits are unsupported")
    if config.get("aux_every", 1) != 1 or config.get("groups_per_step", 1) != 1:
        raise ValueError("unsupported PES batching option")
    if config.get("time_limit_seconds", 0):
        raise ValueError("PES time_limit_seconds is unsupported; use time_budget")
    if not config.get("auto_calibrate", True) or not config.get("freeze_coefficients", True):
        raise ValueError("PES requires automatic calibration and frozen coefficients")
    if config.get("calibration_weights", "stage1") not in ("stage1", "stage2"):
        raise ValueError("invalid PES calibration_weights")
    return config


class Physics:
    def __init__(self, path, config, model, store, valid, backend, steps, stage, checkpoint, native_l0, fused=False):
        from .pes_loss import PESLoss
        self.config = config
        self.fused = fused
        self.pes = PESLoss(path, model, store, valid, backend)
        self.directed = None
        self.step = 0
        if config.get("directed_config"):
            from .directed_loss import DirectedLoss
            directed_path = Path(path).resolve().parent / config["directed_config"]
            self.directed = DirectedLoss(str(directed_path), self.pes, steps)
        if checkpoint is not None:
            self.pes.load_state_dict(checkpoint["loss"])
            if self.pes.coefficients is None:
                raise ValueError("PES checkpoint has no calibrated coefficients")
            self.step = checkpoint["step"]
            if (self.directed is None) != ("directed" not in checkpoint):
                raise ValueError("directed configuration changed on restart")
            if self.directed:
                self.directed.total_steps = checkpoint["directed"]["total_steps"]
                self.directed.load_state_dict(checkpoint["directed"])
                self.directed.set_stage(stage == 2)
                if self.pes.coefficients != self.directed.base_coefficients:
                    raise ValueError("directed baseline coefficients changed on restart")
        elif self.directed:
            self.set_stage(stage)
        else:
            if not math.isfinite(native_l0) or native_l0 <= 0:
                raise ValueError("PES calibration requires finite positive native training loss")
            self.pes.set_coefficients(native_l0, self.pes.calibrate_components())
        self.records = {}
        self.record_count = 0
        self.geometry = None
        self.geometry_graph = None
        self.geometry_graph_attempted = False

    def prepare_geometry(self, structures, cfg, log):
        from .data import QNEPDataStore
        import torch

        refs = [idx for group in self.pes.groups if group["split"] == "train"
                for split, idx in self.pes._refs(group) if split == "train"]
        if self.directed:
            refs += [group[key] for kind, keys in self.directed.refs_by_kind.items()
                     for group in self.directed.groups.get(kind, []) for key in keys]
        refs = list(dict.fromkeys(refs))
        if not refs:
            log("PES CUDA auxiliary cache: no training references")
            return
        try:
            from .fast import Geometry, _check_inputs
            source = self.pes.stores["train"]
            store = QNEPDataStore([structures[i].copy() for i in refs], source.device,
                                  source.dtype, cfg, neighbor_mode="compact")
            _check_inputs(self.pes.model, store, None, min(64, len(refs)), auxiliary=True, force_only=True)
            geometry = Geometry(self.pes.model, store, force_only=True)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            log(f"PES CUDA auxiliary cache unavailable, using fused predictions: {exc}")
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            return
        self.geometry = geometry
        self.geometry_indices = {index: i for i, index in enumerate(refs)}
        log(f"PES CUDA auxiliary cache: {len(refs)} training frames")

    def _predict_fused(self, refs, force_refs):
        import torch

        refs = list(dict.fromkeys(refs))
        force_refs = list(dict.fromkeys(force_refs))
        if not refs and not force_refs:
            return {}, {}
        geometry = getattr(self, "geometry", None)
        if geometry is not None and all(split == "train" and idx in self.geometry_indices
                                        for split, idx in refs + force_refs):
            refs = list(dict.fromkeys(refs + force_refs))
            indices = [self.geometry_indices[idx] for _, idx in refs]
            capacity = (len(refs) + 7) // 8 * 8
            graph_cache = getattr(self, "geometry_graph", None)
            padded_size = graph_cache[0] if graph_cache is not None and len(refs) <= graph_cache[0] else capacity
            padded_ids = torch.tensor(indices + [indices[-1]] * (padded_size - len(indices)),
                                      dtype=torch.int32).to(geometry.device, non_blocking=True)
            ids = padded_ids[:len(refs)]
            paired = getattr(self.pes, "pairwise_energy", False) and self.pes.stores["train"].dtype == torch.float32
            energy_key = "Ei" if paired else "Etot"
            params = tuple(p for p in self.pes.model.parameters() if p.requires_grad)
            if (not self.geometry_graph_attempted and params and ids.is_cuda
                    and all(p.is_cuda and p.device == ids.device and p.dtype == torch.float32 for p in params)):
                self.geometry_graph_attempted = True
                sample_ids = padded_ids
                try:
                    def forward(graph_ids, *graph_params):
                        result = geometry.forward(graph_ids, virial=False,
                                                  parameters=dict(zip(params, graph_params)))
                        return result[energy_key], result["forces"]
                    sample_params = tuple(p.detach().requires_grad_() for p in params)
                    with torch.cuda.device(ids.device):
                        # Keep warm-up AccumulateGrad nodes off the capture leaves.
                        warm = tuple(p.detach().requires_grad_() for p in params)
                        torch.autograd.grad(sum(t.sum() for t in forward(sample_ids, *warm)), warm, allow_unused=True)
                        graph = torch.cuda.make_graphed_callables(
                            forward, (sample_ids, *sample_params), num_warmup_iters=0, allow_unused_input=True)
                    self.geometry_graph = (capacity, graph)
                except (RuntimeError, ValueError, TypeError) as exc:
                    print(f"PES CUDA auxiliary graph unavailable; using regular geometry: {exc}", flush=True)
                    self.geometry_graph = None
            graph_cache = getattr(self, "geometry_graph", None)
            if graph_cache is not None and len(refs) <= graph_cache[0]:
                energy, force = graph_cache[1](padded_ids, *params)
                out = {energy_key: energy, "forces": force}
            else:
                out = geometry.forward(ids, virial=False)
            store = self.pes.stores["train"]
            rows = out[energy_key].unbind(0)
            energies = {ref: rows[i][:store.natoms[ref[1]]] if paired else rows[i]
                        for i, ref in enumerate(refs)}
            positions = {ref: i for i, ref in enumerate(refs)}
            force_rows = out["forces"].unbind(0)
            forces = {ref: force_rows[positions[ref]][:store.natoms[ref[1]]]
                      for ref in force_refs}
            return energies, forces
        return self.pes._predict_needed(refs, force_refs)

    def set_stage(self, stage):
        if self.directed:
            self.directed.set_stage(stage == 2)
            self.pes.coefficients = dict(self.directed.base_coefficients)

    def _fused_losses(self):
        pes_selected = self.pes.draw_selection()
        refs = self.pes.selection_refs(pes_selected)
        force_refs = [r for g in pes_selected["proj"] for r in self.pes._refs(g)[2:]]
        directed_selected = None
        if self.directed:
            directed_selected, directed_refs = self.directed.select(self.step)
            plan = self.directed.prediction_plan(directed_selected, directed_refs)
            for indices, need_force in plan:
                group = [("train", i) for i in indices]
                refs.extend(group)
                if need_force:
                    force_refs.extend(group)
        energies, forces = self._predict_fused(refs, force_refs)
        losses = self.pes.losses_from_predictions(pes_selected, energies, forces)
        directed_losses = {}
        if directed_selected:
            directed_losses, _ = self.directed.evaluate(directed_selected, energies, forces)
        return losses, directed_losses

    def backward(self, native):
        directed_losses, directed_weighted = {}, {}
        if self.fused:
            if native.requires_grad:
                native.backward()
            losses, directed_losses = self._fused_losses()
        else:
            losses = self.pes.sample_losses()
        ramp_steps = int(self.config.get("ramp_steps", 50))
        ramp = 1.0 if self.directed or ramp_steps == 0 else min(1.0, self.step / ramp_steps)
        weighted = {k: ramp * self.pes.coefficients[k] * losses[k] for k in ("ang", "coop", "proj")}
        total = sum(weighted.values()) if self.fused else native + sum(weighted.values())
        if not self.fused and total.requires_grad:
            total.backward()
        if self.directed:
            if not self.fused:
                selected, refs = self.directed.select(self.step)
                plan = self.directed.prediction_plan(selected, refs)
                if plan:
                    energies, forces = self.directed.predict(plan)
                    directed_losses, _ = self.directed.evaluate(selected, energies, forces)
            if directed_losses:
                factor = .1 + .9 * min(self.step / (.1 * self.directed.total_steps), 1.0)
                directed_weighted = {k: factor * self.directed.lambdas[k] * v for k, v in directed_losses.items()}
                active = [v for k, v in directed_weighted.items() if self.directed.lambdas[k] != 0 and v.requires_grad]
                if not self.fused and active:
                    sum(active).backward()
                if self.fused:
                    total = total + sum(active)
        if self.fused and total.requires_grad:
            total.backward()
        self.pending = {"native": native.detach()}
        for prefix, values in (("pes", losses), ("pes_weighted", weighted),
                               ("directed", directed_losses), ("directed_weighted", directed_weighted)):
            self.pending.update({prefix + "_" + k: v.detach() for k, v in values.items()})
        self.pending["total"] = (native.detach() + sum(v.detach() for v in weighted.values())
                                 + sum(v.detach() for v in directed_weighted.values()))

    def success(self):
        self.step += 1
        self.record_count += 1
        for key, value in self.pending.items():
            self.records[key] = self.records.get(key, 0) + value

    def epoch_metrics(self):
        if not self.record_count:
            return {}
        import torch
        keys = list(self.records)
        values = torch.stack([self.records[k] / self.record_count for k in keys]).tolist()
        self.records, self.record_count = {}, 0
        return dict(zip(keys, values))
    def state_dict(self):
        state = {"loss": self.pes.state_dict(), "step": self.step}
        if self.directed:
            state["directed"] = self.directed.state_dict()
        return state
