"""Optional NaCl force and single-ion response objectives."""
from pathlib import Path
from itertools import product

import numpy as np
import torch

from .data import QNEPDataStore, read_qnep_xyz, training_structures
from .ion_groups import cluster_masks, cluster_values

_GROUPS = ("Na-O", "Na-H", "Cl-O", "Cl-H")
_TERMS = ("ion", "shell", "sr", "lr")
_II = ("Na-Na", "Na-Cl", "Cl-Na", "Cl-Cl")
_CHANNELS = {"sr_oh": "sr", "lr_oh": "lr", "sr_ii": "sr_ii", "lr_ii": "lr_ii"}
_PARAMS = ("alpha_ion", "alpha_shell", "alpha_sr", "alpha_lr", "beta_ii", "gamma_ii", "alpha_iso")


def _cluster(config):
    return ("log_only" in config and "weights" not in config) or any(k in config for k in (*_PARAMS, "effective_weights", "r_ct", "shared_shell",
                                     "ion_group_weights", "shell_layer_weights", "sharing_weights"))


def _ratios(config, key, defaults):
    values = config.get(key, defaults)
    if (not isinstance(values, (tuple, list)) or len(values) != len(defaults)
            or any(type(x) not in (int, float) or not np.isfinite(x) or x < 0 for x in values)):
        raise ValueError(f"{key} requires {len(defaults)} finite nonnegative weights")
    return values


def resolve_weights(config):
    legacy = config.get("weights", {})
    overrides = config.get("effective_weights", {})
    if not isinstance(legacy, dict) or set(legacy) - set(_TERMS):
        raise ValueError("Invalid ion weights")
    if not isinstance(overrides, dict) or set(overrides) - _CHANNELS.keys():
        raise ValueError("Invalid effective_weights")
    vals = [config.get(k, 0.) for k in _PARAMS]
    if any(type(x) not in (float, int) or x < 0 or not np.isfinite(x)
           for x in (*vals, *legacy.values(), *overrides.values())):
        raise ValueError("Invalid ion weights")
    weights = (dict.fromkeys(_TERMS, 0.) if _cluster(config) else
               dict(ion=.05, shell=.10, sr=float(config.get("response") is not None), lr=0.))
    weights.update(legacy)
    for key in _TERMS:
        weights[key] = config.get("alpha_"+key, weights[key])
    weights.update(sr_ii=weights["sr"]*config.get("beta_ii", 0.),
                   lr_ii=weights["lr"]*config.get("gamma_ii", 0.), iso=config.get("alpha_iso", 0.))
    weights.update({_CHANNELS[k]: v for k, v in overrides.items()})
    return weights


def _distances(delta, cell, radius):
    """Minimum image within radius, also for non-reduced row-vector cells."""
    inv = np.linalg.inv(cell)
    frac = delta @ inv
    wrapped = (frac - np.rint(frac)) @ cell
    if np.count_nonzero(cell - np.diag(np.diag(cell))) == 0:
        return np.linalg.norm(wrapped, axis=-1)
    # Any shorter image has |fractional component| <= radius * reciprocal norm.
    bound = np.floor(radius * np.linalg.norm(inv, axis=0) + .5 + 1e-12).astype(int)
    best = np.full(delta.shape[:-1], np.inf)
    for shift in product(*(range(-n, n + 1) for n in bound)):
        dr = wrapped + shift @ cell
        np.minimum(best, np.einsum("...i,...i->...", dr, dr), out=best)
    return np.sqrt(best)


def _static(frame, shells):
    names, pos = np.array(frame["species"]), frame["positions"]
    masks = np.zeros((len(pos), 10), dtype=bool)
    for a, ion in enumerate(("Na", "Cl")):
        masks[:, a] = names == ion
        if not shells or not masks[:, a].any():
            continue
        r = max(shells[key][1] for key in _GROUPS[2*a:2*a+2])
        nearest = np.full(len(pos), np.inf)
        for center in pos[masks[:, a]]:
            np.minimum(nearest, _distances(pos - center, frame["cell"], r), out=nearest)
        for b, target in enumerate(("O", "H")):
            j = 2*a + b
            lo, hi = shells[_GROUPS[j]]
            masks[:, 2+2*j] = (names == target) & (nearest <= lo)
            masks[:, 3+2*j] = (names == target) & (nearest > lo) & (nearest <= hi)
    return masks


def _mean(values, count):
    present = count > 0
    return (values * present).sum() / present.sum().clamp_min(1)


def _static_values(error, counts, layer_weights):
    mse = error / (3*counts.clamp_min(1))
    layers = counts[2:].view(4, 2)
    w = (layers > 0) * layer_weights
    grouped = (mse[2:].view(4, 2)*w).sum(1) / w.sum(1).clamp_min(.3)
    return _mean(mse[:2], counts[:2]), _mean(grouped, layers.sum(1))


def _response_values(error, counts, scale):
    mse = scale * error / (3*counts.clamp_min(1))
    return _mean(mse[:4], counts[:4]), _mean(mse[4:], counts[4:])


def _positive(x):
    if isinstance(x, bool) or not np.isfinite(float(x)) or float(x) <= 0:
        raise ValueError("Expected a finite positive response scale or displacement")
    return float(x)


class IonLoss:
    def __init__(self, path, config, frames, cfg, model, store, backend, neighbor_mode,
                 step=0, use_cuda=False, batch_size=1, validation=False):
        self.model, self.backend, self.step = model, backend, step
        self.device, self.dtype = store.device, store.dtype
        self.records, self.n = {}, 0
        response = config.get("response")
        self.weights = resolve_weights(config)
        logs = config.get("log_only", [])
        if not isinstance(logs, list) or any(k not in _CHANNELS for k in logs):
            raise ValueError("log_only must list response channels")
        self.logged = {_CHANNELS[k] for k in logs}
        if any(self.weights[k] for k in self.logged):
            raise ValueError("log_only requires zero effective training weight")
        self.iso = None
        if self.weights["iso"]:
            from .iso_loss import IsoLoss
            if not config.get("iso"):
                raise ValueError("Missing iso configuration")
            self.iso = IsoLoss(config["iso"], frames, store, model, backend)
        cluster = _cluster(config)
        self.cluster = cluster
        shells = config.get("shells") if self.weights["shell"] else None
        if self.weights["shell"]:
            if not shells or set(shells) != set(_GROUPS) or any(
                    len(x) != 2 or not (0 <= x[0] <= x[1] < np.inf) for x in shells.values()):
                raise ValueError("shells requires four ordered [r1, r2] radii")
        self.static = self.weights["ion"] or self.weights["shell"]
        if self.static:
            if not store.has_forces:
                raise ValueError("Ion/Shell require static force labels")
            if cluster:
                ct = _positive(config.get("r_ct", 2.6923))
                shared = config.get("shared_shell", True)
                if type(shared) is not bool or (shells and any(not 0 < a < b for a,b in shells.values())):
                    raise ValueError("Expected boolean shared_shell and 0 < r1 < r2")
                sharing = _ratios(config, "sharing_weights", (1., 1.5, 2.))
                masks = [cluster_masks(f, shells, ct, shared, _distances, sharing) for f in frames]
                self.ion_weights = torch.tensor(_ratios(config, "ion_group_weights", (.7, .3)),
                                                device=self.device, dtype=self.dtype)
            else:
                masks = [_static(f, shells) for f in frames]
            self.masks = torch.as_tensor(np.concatenate(masks), device=self.device)
            self.offsets = torch.as_tensor(store._nat_cum[:-1], device=self.device)
            self.layer_weights = torch.tensor(_ratios(config, "shell_layer_weights", (.7, .3)),
                                              device=self.device, dtype=self.dtype)
        self.pools = {}
        self.calibration = None
        self.geometry = None
        self.native_geometry = None
        self.channels = {k for k in _CHANNELS.values() if self.weights[k]} | self.logged
        if self.channels:
            if not response:
                raise ValueError("Missing response configuration")
            self._prepare(Path(path).parent, response, cfg, neighbor_mode, validation=validation)
        if use_cuda and self.device.type == "cuda" and self.dtype == torch.float32 and neighbor_mode == "compact":
            if self.pools:
                self.geometry = self._cache(self.responses, 2*len(self.pools), True)
            if len(set(store.natoms)) == 1:
                self.native_geometry = self._cache(store, batch_size, False)

        self.graph_ready = self.native_geometry is not None and (not self.pools or self.geometry is not None)
        if self.graph_ready:
            self.graph_step = torch.tensor(step, device=self.device, dtype=torch.long)
            self.graph_n = torch.zeros((), device=self.device, dtype=self.dtype)
            self.graph_records = {}
            if self.static:
                self.graph_masks = self.masks.reshape(len(store.natoms), self.native_geometry.atoms, -1).to(self.dtype)
            self.graph_pools = []
            for pool in self.pools.values():
                atoms = self.geometry.atoms
                ids, hs, masks, refs = [], [], [], []
                for idx, h, mask, ref in pool:
                    ids.append((idx, idx + 1))
                    hs.append(h)
                    masks.append(torch.nn.functional.pad(mask, (0, 0, 0, atoms - len(mask))))
                    refs.append(torch.nn.functional.pad(ref, (0, 0, 0, atoms - len(ref))))
                self.graph_pools.append((torch.tensor(ids, device=self.device, dtype=torch.long),
                                         torch.tensor(hs, device=self.device, dtype=self.dtype),
                                         torch.stack(masks), torch.stack(refs)))

    def _cache(self, store, size, auxiliary):
        try:
            from .fast import Geometry, _check_inputs
            _check_inputs(self.model, store, None, size, auxiliary=auxiliary, force_only=auxiliary)
            return Geometry(self.model, store, force_only=auxiliary)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            print(f"Ion geometry cache unavailable ({exc}), using streaming batches")
            return None

    def batches(self, chunks):
        # _check_inputs requires complete E/F and uniform virial availability.
        cache = self.native_geometry
        a = cache.atoms
        for ci in chunks:
            ids = torch.as_tensor(ci, device=self.device)
            n = len(ci)
            batch = {k: v.index_select(0, ids) for k, v in cache.targets.items()}
            mask = torch.ones(n, dtype=torch.bool, device=self.device)
            batch.update(N=n*a, num_structures=n, has_e=True, has_f=True, has_v=cache.has_virial,
                         energy_mask=mask, virial_mask=mask, force_mask=mask.repeat_interleave(a),
                         atom_types=cache.types.index_select(0, ids).flatten(),
                         struct_idx=torch.arange(n, device=self.device).repeat_interleave(a),
                         struct_offsets=torch.arange(n, device=self.device)*a,
                         forces=batch["forces"].reshape(-1, 3))
            yield batch

    def _prepare(self, root, spec, cfg, mode, validation=False):
        frames = read_qnep_xyz(str(root / spec["file"]))
        rc = max(cfg["cutoff_radial"], cfg["cutoff_angular"], cfg.get("zbl") or 0.)
        endpoints, used = [], set()
        terms = ("sr", "lr", "sr_ii", "lr_ii") if self.channels.intersection(("sr_ii", "lr_ii")) else ("sr", "lr")
        ss, count = np.zeros(4*len(terms)), np.zeros(4*len(terms), dtype=int)
        train = self.channels - self.logged
        r_sr = _positive(spec.get("r_sr", 5.5))
        for pair in spec["pairs"]:
            ids = [pair[k] for k in ("parent", "plus", "minus")]
            if (any(type(i) is not int or not 0 <= i < len(frames) for i in ids)
                    or len(set(ids)) != 3 or used.intersection(ids[1:])):
                raise ValueError("Invalid or duplicate response indices")
            used.update(ids[1:])
            parent, plus, minus = (frames[i] for i in ids)
            pos, cell = parent["positions"], parent["cell"]
            j, h = pair["ion"], _positive(pair["h"])
            names = np.asarray(parent["species"])
            u = np.asarray(pair["direction"], dtype=float)
            if (type(j) is not int or not 0 <= j < len(pos) or names[j] not in ("Na", "Cl")
                    or u.shape != (3,) or not np.isclose(u @ u, 1., atol=1e-6, rtol=0)):
                raise ValueError("Expected one Na/Cl and a unit direction")
            for sign, end in ((1, plus), (-1, minus)):
                if (not np.array_equal(names, end["species"]) or
                        not np.allclose(cell, end["cell"], rtol=0, atol=1e-7) or
                        end["charge"] != parent["charge"] or end.get("forces") is None or
                        not np.isfinite(end["forces"]).all()):
                    raise ValueError("Inconsistent response endpoints or force labels")
                diff = end["positions"] - pos
                diff[j] -= sign*h*u
                if not (_distances(diff, cell, 1e-6) <= 1e-6).all():
                    raise ValueError("Response endpoints must displace only the specified ion")
            dist = _distances(pos - pos[j], cell, max(r_sr, 2*rc+h))
            valid = np.ones(len(pos), dtype=bool)
            if "targets" in pair:
                targets = pair["targets"]
                if any(type(i) is not int or not 0 <= i < len(pos) for i in targets):
                    raise ValueError("Invalid response target")
                valid = np.isin(np.arange(len(pos)), targets)
            valid[j] = False
            masks = np.zeros((len(pos), len(ss)))
            for k, term in enumerate(terms):
                if term not in self.channels:
                    continue
                region = dist <= r_sr if term.startswith("sr") else dist > max(r_sr, 2*rc+h)
                for g, name in enumerate(_GROUPS if k < 2 else _II):
                    ion, target = name.split("-")
                    if names[j] == ion:
                        masks[:, 4*k+g] = valid & (names == target) & region
            # Logging must not insert extra pairs into the training rotation.
            if not any(masks[:, 4*k:4*k+4].any() for k,t in enumerate(terms) if t in (train or self.logged)):
                continue
            if len(terms) == 4:
                # One unit of mass per nonempty II pair, independent of its ion count.
                masks[:, 8:] /= np.maximum(1, masks[:, 8:].sum(0))
            ref = (plus["forces"] - minus["forces"]) / (2*h)
            ss += masks.T @ np.sum(ref**2, axis=1)
            count += masks.sum(0).round().astype(int)
            self.pools.setdefault(names[j], []).append((len(endpoints), h, masks, ref))
            endpoints.extend((plus, minus))
        f0 = 1. if validation else _positive(spec.get("f0", 0))
        scale = np.zeros_like(ss)
        for k, term in enumerate(terms):
            if term not in self.channels:
                continue
            if not count[4*k:4*k+4].any():
                if term in self.logged and count.any():
                    continue
                raise ValueError(f"No valid {term} targets")
            for g, group in enumerate(_GROUPS if k < 2 else _II):
                i = 4*k + g
                if count[i]:
                    if validation:
                        continue
                    region = term[:2]
                    ref = spec.get("k_ref", {}).get(region, {}).get(group)
                    if ref is None:
                        floor = spec.get("k_min", {}).get(region, {}).get(group)
                        if floor is None:
                            raise ValueError(f"Missing k_ref or k_min for {region} {group}")
                        ref = max(_positive(floor), np.sqrt(ss[i] / (3*count[i])))
                    scale[i] = (f0 / _positive(ref))**2
        self.calibration = {"counts": count.tolist(), "scale": scale.tolist()}
        self.scale = torch.as_tensor(scale, dtype=self.dtype, device=self.device)
        self.responses = QNEPDataStore(training_structures(endpoints, cfg, mode),
                                       self.device, self.dtype, cfg, neighbor_mode=mode)
        self.pools = {k: [(idx, h, torch.as_tensor(mask, device=self.device, dtype=self.dtype),
                            torch.as_tensor(ref, device=self.device, dtype=self.dtype))
                           for idx, h, mask, ref in pool] for k, pool in self.pools.items()}

    def static_values(self, error, counts, layers):
        if self.cluster:
            return cluster_values(error, counts, layers, self.ion_weights)
        return _static_values(error, counts, layers)

    def terms(self, indices, batch, out):
        zero = batch["energy"].new_zeros(())
        values = dict.fromkeys(_TERMS, zero)
        self.pending = {}
        if self.static and batch["has_f"]:
            starts = self.offsets.index_select(0, torch.as_tensor(indices, device=self.device))
            rows = torch.arange(batch["N"], device=self.device) + (starts - batch["struct_offsets"])[batch["struct_idx"]]
            mask = self.masks.index_select(0, rows).to(self.dtype) * batch["force_mask"][:, None]
            counts = mask.sum(0)
            error = mask.T @ (out["forces"] - batch["forces"]).square().sum(1)
            values["ion"], values["shell"] = self.static_values(error, counts, self.layer_weights)
            self.pending["static_counts"] = counts
        if self.pools:
            selected = [pool[self.step % len(pool)] for pool in self.pools.values()]
            ids = [i for idx, *_ in selected for i in (idx, idx+1)]
            sizes = [self.responses.natoms[i] for i in ids]
            if self.geometry is not None:
                ix = torch.tensor(ids, device=self.device, dtype=torch.int32)
                force = self.geometry.forward(ix, virial=False)["forces"]
                chunks = [f[:n] for f, n in zip(force.unbind(), sizes)]
            else:
                b = self.responses.collate(ids)
                force = self.model.compute_properties_qnep(
                    b, b["ktab"], b["ktab_off"], b["batch_kidx"], b["batch_koff"],
                    need_forces=True, need_virial=False, backend=self.backend)["forces"]
                chunks = force.split(sizes)
            stats = []
            for i, (_, h, masks, ref) in enumerate(selected):
                pred = (chunks[2*i] - chunks[2*i+1]) / (2*h)
                stats.append(masks.T @ torch.stack((
                    (pred-ref).square().sum(1), (pred.detach()*ref).sum(1),
                    ref.square().sum(1), torch.ones_like(ref[:, 0])), 1))
            err, cross, norm, counts = sum(stats).T
            self.pending.update(response_counts=counts.detach(), sse=err.detach(), cross=cross.detach(), norm=norm.detach())
            self._responses(values, err, counts)
        return values

    def _responses(self, values, err, counts):
        values["sr"], values["lr"] = _response_values(err[:8], counts[:8], self.scale[:8])
        if len(err) > 8:
            values["sr_ii"], values["lr_ii"] = _response_values(err[8:], counts[8:].round(), self.scale[8:])

    def _total(self, values, pending, parameters, lambda_f, lambda_e):
        if self.iso is not None:
            values["iso"] = self.iso.loss(self.native_geometry, parameters, pending)
        total = values["ion"].new_zeros(())
        for k, v in values.items():
            factor = (lambda_e if k == "iso" else lambda_f) * self.weights[k]
            pending[k] = v.detach()
            weighted = factor*v if factor else v.new_zeros(())
            pending["weighted_"+k] = weighted.detach()
            if factor:
                total = total + weighted
        return total

    def loss(self, indices, batch, out, lambda_f, lambda_e=1.):
        values = self.terms(indices, batch, out)
        return self._total(values, self.pending, None, lambda_f, lambda_e)

    def graph_loss(self, ids, active, out, parameters, lambda_f, lambda_e=1.):
        zero = out["forces"].new_zeros(())
        values = dict.fromkeys(_TERMS, zero)
        pending = {}
        if self.static:
            ix = ids.to(torch.long)
            mask = self.graph_masks.index_select(0, ix) * active.reshape(-1, 1, 1)
            target = self.native_geometry.targets["forces"].index_select(0, ix)
            counts = mask.sum((0, 1))
            error = mask.flatten(0, 1).T @ (out["forces"] - target).square().sum(-1).reshape(-1)
            values["ion"], values["shell"] = self.static_values(error, counts, self.layer_weights)
            pending["static_counts"] = counts
        if self.graph_pools:
            selected = []
            for pool in self.graph_pools:
                index = (self.graph_step % len(pool[0])).reshape(1)
                selected.append(tuple(x.index_select(0, index) for x in pool))
            response_ids = torch.cat([x[0].reshape(-1) for x in selected])
            force = self.geometry.forward(response_ids, parameters=parameters, virial=False)["forces"]
            h = torch.cat([x[1] for x in selected])
            masks = torch.cat([x[2] for x in selected])
            ref = torch.cat([x[3] for x in selected])
            pred = (force[0::2] - force[1::2]) / (2*h[:, None, None])
            stats = torch.stack(((pred-ref).square().sum(-1), (pred.detach()*ref).sum(-1),
                                 ref.square().sum(-1), torch.ones_like(ref[..., 0])), dim=-1)
            err, cross, norm, counts = masks.transpose(1, 2).bmm(stats).sum(0).T
            pending.update(response_counts=counts.detach(), sse=err.detach(), cross=cross.detach(), norm=norm.detach())
            self._responses(values, err, counts)
        total = self._total(values, pending, parameters, lambda_f, lambda_e)
        # One masked accumulation for all diagnostics, including per-pair Iso errors.
        self.graph_pending = torch.cat([v.detach().reshape(-1) for v in pending.values()])
        if not self.graph_records:
            self.graph_buffer = torch.zeros_like(self.graph_pending)
            parts = self.graph_buffer.split([v.numel() for v in pending.values()])
            self.graph_records = {k: x.view_as(v) for (k, v), x in zip(pending.items(), parts)}
        return total

    def graph_success(self, finite):
        self.graph_step.add_(finite.to(torch.long))
        self.graph_n.add_(finite.to(self.dtype))
        self.graph_buffer.add_(torch.where(finite, self.graph_pending, 0.))

    def success(self):
        self.step += 1
        if self.graph_ready:
            self.graph_step.add_(1)
        self.n += 1
        for k, v in self.pending.items():
            self.records[k] = self.records.get(k, 0) + v

    def epoch_metrics(self):
        if self.graph_ready:
            self.step = int(self.graph_step.item())
            graph_n = int(self.graph_n.item())
            if graph_n:
                self.n += graph_n
                values = self.graph_buffer.to("cpu", copy=True)
                parts = values.split([v.numel() for v in self.graph_records.values()])
                self.records = {k: x.view_as(v) for (k, v), x in zip(self.graph_records.items(), parts)}
            self.graph_n.zero_()
            if self.graph_records:
                self.graph_buffer.zero_()
        data = self.records
        result = {k: float(v / self.n) for k, v in data.items() if v.ndim == 0}
        for k in ("iso_total_error", "iso_per_nacl_error"):
            if k in data:
                result[k] = (data[k] / self.n).tolist()
        if result.get("iso_sign_count") == 0:
            result["iso_sign_accuracy"] = None
        for k in ("static_counts", "response_counts"):
            if k in data:
                result[k] = data[k].tolist()
        if "sse" in data:
            result["response_rmse"] = [np.sqrt(x/(3*n)) if n else None
                                       for x, n in zip(data["sse"].tolist(), result["response_counts"])]
            result["slope"] = [x/y if y else None for x, y in zip(data["cross"].tolist(), data["norm"].tolist())]
            result["response_relative"] = [np.sqrt(x/y) if y else None
                                           for x, y in zip(data["sse"].tolist(), data["norm"].tolist())]
        self.records, self.n = {}, 0
        return result

    def validation_metrics(self, batch_size):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        pairs = [pair for pool in self.pools.values() for pair in pool]
        self.records, self.n = {}, 0
        with torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                selected = pairs[start:start + batch_size]
                ids = [i for idx, *_ in selected for i in (idx, idx + 1)]
                batch = self.responses.collate(ids)
                force = self.model.compute_properties_qnep(
                    batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
                    batch["batch_koff"], need_forces=True, need_virial=False,
                    backend=self.backend)["forces"]
                chunks = force.split([self.responses.natoms[i] for i in ids])
                for i, (_, h, masks, ref) in enumerate(selected):
                    pred = (chunks[2*i] - chunks[2*i+1]) / (2*h)
                    stats = masks.T @ torch.stack(((pred-ref).square().sum(1),
                        (pred*ref).sum(1), ref.square().sum(1), torch.ones_like(ref[:, 0])), 1)
                    for key, value in zip(("sse", "cross", "norm", "response_counts"), stats.T):
                        self.records[key] = self.records.get(key, 0) + value
                    self.n += 1
        return self.epoch_metrics()


def validation_response(path, spec, cfg, model, store_val, backend, neighbor_mode):
    if not spec.get("channels"):
        raise ValueError("Validation channels must not be empty")
    return IonLoss(path, dict(log_only=spec["channels"], response=spec), [], cfg,
                   model, store_val, backend, neighbor_mode, validation=True)
