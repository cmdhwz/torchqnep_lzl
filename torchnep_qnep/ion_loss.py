"""Optional NaCl force and single-ion response objectives."""
from pathlib import Path
from itertools import product

import numpy as np
import torch

from .data import QNEPDataStore, read_qnep_xyz, training_structures

_GROUPS = ("Na-O", "Na-H", "Cl-O", "Cl-H")
_TERMS = ("ion", "shell", "sr", "lr")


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
                 step=0, use_cuda=False, batch_size=1):
        self.model, self.backend, self.step = model, backend, step
        self.device, self.dtype = store.device, store.dtype
        self.records, self.n = {}, 0
        response = config.get("response")
        self.weights = dict(ion=.05, shell=.10, sr=float(response is not None), lr=0.)
        self.weights.update(config.get("weights", {}))
        if set(self.weights) != set(_TERMS) or any(isinstance(v, bool) or not np.isfinite(v) or v < 0
                                                   for v in self.weights.values()):
            raise ValueError("Invalid ion weights")
        shells = config.get("shells") if self.weights["shell"] else None
        if self.weights["shell"]:
            if not shells or set(shells) != set(_GROUPS) or any(
                    len(x) != 2 or not (0 <= x[0] <= x[1] < np.inf) for x in shells.values()):
                raise ValueError("shells requires four ordered [r1, r2] radii")
        self.static = self.weights["ion"] or self.weights["shell"]
        if self.static:
            if not store.has_forces:
                raise ValueError("Ion/Shell require static force labels")
            self.masks = torch.as_tensor(np.concatenate([_static(f, shells) for f in frames]),
                                         device=self.device)
            self.offsets = torch.as_tensor(store._nat_cum[:-1], device=self.device)
            self.layer_weights = torch.tensor([.7, .3], device=self.device, dtype=self.dtype)
        self.pools = {}
        self.calibration = None
        self.geometry = None
        self.native_geometry = None
        if self.weights["sr"] or self.weights["lr"]:
            if not response:
                raise ValueError("Missing response configuration")
            if self.weights["lr"] and (not cfg["charge_mode"] or response.get("lr_verified") is not True):
                raise ValueError("LR requires qNEP and lr_verified=true")
            self._prepare(Path(path).parent, response, cfg, neighbor_mode)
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
                self.graph_masks = self.masks.reshape(len(store.natoms), self.native_geometry.atoms, 10).to(self.dtype)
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

    def _prepare(self, root, spec, cfg, mode):
        frames = read_qnep_xyz(str(root / spec["file"]))
        rc = max(cfg["cutoff_radial"], cfg["cutoff_angular"], cfg.get("zbl") or 0.)
        endpoints, used = [], set()
        ss, count = np.zeros(8), np.zeros(8, dtype=int)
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
            dist = _distances(pos - pos[j], cell, max(5.5, 2*rc+h))
            valid = np.ones(len(pos), dtype=bool)
            if "targets" in pair:
                targets = pair["targets"]
                if any(type(i) is not int or not 0 <= i < len(pos) for i in targets):
                    raise ValueError("Invalid response target")
                valid = np.isin(np.arange(len(pos)), targets)
            masks = np.zeros((len(pos), 8), dtype=bool)
            for g, name in enumerate(_GROUPS):
                ion, target = name.split("-")
                if names[j] != ion:
                    continue
                allowed = valid & (names == target)
                if self.weights["sr"]:
                    masks[:, g] = allowed & (dist <= 5.5)
                if self.weights["lr"]:
                    masks[:, g+4] = allowed & (dist > max(5.5, 2*rc+h))
            if not masks.any():
                continue
            ref = (plus["forces"] - minus["forces"]) / (2*h)
            ss += masks.T @ np.sum(ref**2, axis=1)
            count += masks.sum(0)
            self.pools.setdefault(names[j], []).append((len(endpoints), h, masks, ref))
            endpoints.extend((plus, minus))
        f0 = _positive(spec["f0"])
        scale = np.zeros(8)
        for k, term in enumerate(("sr", "lr")):
            if not self.weights[term]:
                continue
            if not count[4*k:4*k+4].any():
                raise ValueError(f"No valid {term} targets")
            for g, group in enumerate(_GROUPS):
                i = 4*k + g
                if count[i]:
                    floor = _positive(spec.get("k_min", {}).get(term, {}).get(group, 0))
                    scale[i] = (f0 / max(floor, np.sqrt(ss[i] / (3*count[i]))))**2
        self.calibration = {"counts": count.tolist(), "scale": scale.tolist()}
        self.scale = torch.as_tensor(scale, dtype=self.dtype, device=self.device)
        self.responses = QNEPDataStore(training_structures(endpoints, cfg, mode),
                                       self.device, self.dtype, cfg, neighbor_mode=mode)
        self.pools = {k: [(idx, h, torch.as_tensor(mask, device=self.device, dtype=self.dtype),
                            torch.as_tensor(ref, device=self.device, dtype=self.dtype))
                           for idx, h, mask, ref in pool] for k, pool in self.pools.items()}

    def terms(self, indices, batch, out):
        zero = batch["energy"].new_zeros(())
        values = dict.fromkeys(_TERMS, zero)
        self.pending = {}
        if self.static and batch["has_f"]:
            starts = self.offsets.index_select(0, torch.as_tensor(indices, device=self.device))
            rows = torch.arange(batch["N"], device=self.device) + (starts - batch["struct_offsets"])[batch["struct_idx"]]
            mask = (self.masks.index_select(0, rows) & batch["force_mask"][:, None].bool()).to(self.dtype)
            counts = mask.sum(0)
            error = mask.T @ (out["forces"] - batch["forces"]).square().sum(1)
            values["ion"], values["shell"] = _static_values(error, counts, self.layer_weights)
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
            self.pending.update(response_counts=counts, sse=err.detach(), cross=cross, norm=norm)
            values["sr"], values["lr"] = _response_values(err, counts, self.scale)
        return values

    def loss(self, indices, batch, out, lambda_f):
        values = self.terms(indices, batch, out)
        weighted = {k: lambda_f*self.weights[k]*v for k, v in values.items()}
        for k in values:
            self.pending[k] = values[k].detach()
            self.pending["weighted_"+k] = weighted[k].detach()
        return sum(weighted.values())

    def graph_loss(self, ids, active, out, parameters, lambda_f):
        zero = out["forces"].new_zeros(())
        values = dict.fromkeys(_TERMS, zero)
        pending = {}
        if self.static:
            ix = ids.to(torch.long)
            mask = self.graph_masks.index_select(0, ix) * active.reshape(-1, 1, 1)
            target = self.native_geometry.targets["forces"].index_select(0, ix)
            counts = mask.sum((0, 1))
            error = mask.reshape(-1, 10).T @ (out["forces"] - target).square().sum(-1).reshape(-1)
            values["ion"], values["shell"] = _static_values(error, counts, self.layer_weights)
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
            pending.update(response_counts=counts, sse=err.detach(), cross=cross, norm=norm)
            values["sr"], values["lr"] = _response_values(err, counts, self.scale)
        weighted = {k: lambda_f*self.weights[k]*v for k, v in values.items()}
        for k in values:
            pending[k] = values[k].detach()
            pending["weighted_"+k] = weighted[k].detach()
        self.graph_pending = pending
        for k, v in pending.items():
            if k not in self.graph_records:
                self.graph_records[k] = torch.zeros_like(v)
        return sum(weighted.values())

    def graph_success(self, finite):
        self.graph_step.add_(finite.to(torch.long))
        self.graph_n.add_(finite.to(self.dtype))
        for k, v in self.graph_pending.items():
            self.graph_records[k].add_(torch.where(finite, v, torch.zeros_like(v)))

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
                for k, v in self.graph_records.items():
                    self.records[k] = self.records.get(k, 0) + v.clone()
            self.graph_n.zero_()
            for v in self.graph_records.values():
                v.zero_()
        data = self.records
        result = {k: float(v / self.n) for k, v in data.items() if v.ndim == 0}
        for k in ("static_counts", "response_counts"):
            if k in data:
                result[k] = data[k].tolist()
        if "sse" in data:
            result["response_rmse"] = [np.sqrt(x/(3*n)) if n else None
                                       for x, n in zip(data["sse"].tolist(), result["response_counts"])]
            result["slope"] = [x/y if y else None for x, y in zip(data["cross"].tolist(), data["norm"].tolist())]
        self.records, self.n = {}, 0
        return result
