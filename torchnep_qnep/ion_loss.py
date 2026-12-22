"""Optional NaCl force and single-ion response objectives."""
from pathlib import Path
from itertools import product

import numpy as np
import torch

from .data import QNEPDataStore, ValidationBatches, read_qnep_xyz, training_structures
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


def _group_weights(config, device, dtype):
    rows = [config.get(key + "_group_weights", {}) for key in ("sr", "lr")]
    values = [row.get(name, 1.) for groups in (_GROUPS, _II) for row in rows for name in groups]
    if all(x == 1 for x in values):
        return None
    return torch.tensor(values, device=device, dtype=dtype)


def _weighted_responses(error, counts, scale, weights):
    # Each four-column block has its own normalization. II counts represent pairs.
    counts = torch.cat((counts[:8], counts[8:].round())) if counts.numel() > 8 else counts
    w = (weights[:counts.numel()] * (counts > 0)).view(-1, 4)
    denom = w.sum(1)
    mse = scale * error / (3 * counts.clamp_min(1))
    return (w * mse.view(-1, 4)).sum(1) / torch.where(denom > 0, denom, 1.)


def _fixed_response(counts, lengths, weights):
    # A rotating pool can be folded only if every choice has the same counts.
    pools = counts.split(lengths)
    if not all(torch.equal(pool, pool[:1].expand_as(pool)) for pool in pools):
        return None
    total = torch.stack([pool[0] for pool in pools]).sum(0)
    if total.numel() > 8:
        total[8:] = total[8:].round()
    active = (total > 0).to(total.dtype)
    if weights is not None:
        active *= weights[:total.numel()]
    active = active.view(-1, 4)
    denom = active.sum(1)
    return 3 * total.clamp_min(1), active, torch.where(denom > 0, denom, 1.)


def _pairs(pairs):
    """Allow one parent/ion with several ordered, explicitly labelled displacements."""
    for pair in pairs:
        if "directions" not in pair:
            yield pair
            continue
        entries = pair["directions"]
        if (not isinstance(entries, list) or not entries or
                any(k in pair for k in ("plus", "minus", "direction"))):
            raise ValueError("Expected directions instead of individual endpoints")
        common = {k: v for k, v in pair.items() if k != "directions"}
        seen = set()
        for item in entries:
            if (not isinstance(item, dict) or not {"plus", "minus", "direction"} <= item.keys()
                    or set(item) - {"plus", "minus", "direction", "h", "targets"}):
                raise ValueError("Invalid directions entry")
            expanded = {**common, **item}
            ids = [expanded.get(k) for k in ("parent","plus","minus")]
            if (any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != 3
                    or type(expanded.get("ion")) is not int or type(expanded.get("h")) not in (int, float)):
                raise ValueError("Invalid multi-direction indices")
            u = np.asarray(item["direction"], dtype=float)
            if u.shape != (3,) or not np.isclose(u @ u, 1., atol=1e-6, rtol=0):
                raise ValueError("Expected a unit direction")
            axis = tuple(np.round(u, 8))
            key = (_positive(expanded.get("h")), min(axis, tuple(-x for x in axis)))
            if key in seen:
                raise ValueError("Repeated central-difference axis and step")
            seen.add(key)
            yield expanded


def resolve_weights(config):
    for key in ("sr_group_weights", "lr_group_weights"):
        row = config.get(key, {})
        if (not isinstance(row, dict) or set(row) - set(_GROUPS + _II) or
                any(type(x) not in (int, float) or not 0 <= x <= np.finfo(np.float32).max / 4
                    for x in row.values())):
            raise ValueError(f"{key} requires nonnegative finite directed pair weights")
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
                 step=0, use_cuda=False, batch_size=1, validation=False, native_structures=None):
        self.model, self.backend, self.step = model, backend, step
        self.device, self.dtype = store.device, store.dtype
        self.records, self.n = {}, 0
        response = config.get("response")
        self.weights = resolve_weights(config)
        self.group_weights = _group_weights(config, self.device, self.dtype)
        self.detail = None
        self.direction_summary = []
        if validation and "detail_radii" in response:
            from .response_detail import ResponseDetail
            self.detail = ResponseDetail(response["detail_radii"])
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
            self._prepare(Path(path).parent, response, cfg, neighbor_mode, validation=validation,
                          retain_structures=native_structures is not None)
        if use_cuda and self.device.type == "cuda" and self.dtype == torch.float32 and neighbor_mode == "compact":
            native_valid = False
            if len(set(store.natoms)) == 1:
                try:
                    from .fast import _check_inputs
                    _check_inputs(self.model, store, None, batch_size, auxiliary=False, force_only=False)
                    native_valid = True
                except (ImportError, OSError, ValueError, RuntimeError) as exc:
                    print(f"Ion geometry cache unavailable ({exc}), using streaming batches")
            if self.pools and native_valid and all(
                    n <= store.natoms[0] for n in self.responses.natoms):
                try:
                    endpoints = [dict(f) for f in (self.response_structures if native_structures is not None
                                                   else self.endpoints)]
                    for f in endpoints:
                        if f.get("energy") is None:
                            f["energy"] = 0.
                        if store.has_virial and f.get("virial") is None:
                            f["virial"] = np.zeros(9)
                        elif not store.has_virial:
                            f.pop("virial", None)
                    merged_structures = (native_structures + endpoints if native_structures is not None
                                         else training_structures(list(frames) + endpoints, cfg, neighbor_mode))
                    merged = QNEPDataStore(merged_structures,
                                           self.device, self.dtype, cfg, neighbor_mode=neighbor_mode)
                    joint = self._cache(merged, batch_size + 2*len(self.pools), False,
                                        force_only=not store.has_virial and self.iso is None)
                    if joint is not None:
                        joint.native_count = store.n
                        self.native_geometry = self.geometry = joint
                except (ValueError, RuntimeError, KeyError) as exc:
                    print(f"Joint ion geometry unavailable ({exc}), using separate caches")
            if native_valid and self.native_geometry is None:
                self.native_geometry = self._cache(store, batch_size, False)
            if self.pools and self.geometry is None:
                self.geometry = self._cache(self.responses, 2*len(self.pools), True)

        if self.pools:
            del self.endpoints
        if hasattr(self, "response_structures"):
            del self.response_structures

        self.graph_ready = self.native_geometry is not None and (not self.pools or self.geometry is not None)
        self.joint_offset = store.n if self.geometry is not None and self.geometry is self.native_geometry else 0
        self.packed_ready = self.graph_ready and (self.joint_offset > 0 or (not self.pools and self.iso is None))
        if self.graph_ready:
            self.graph_step = torch.tensor(step, device=self.device, dtype=torch.long)
            self.graph_n = torch.zeros((), device=self.device, dtype=self.dtype)
            self.graph_records = {}
            if self.static:
                self.graph_masks = self.masks.reshape(len(store.natoms), self.native_geometry.atoms, -1).to(self.dtype)
                self.graph_static_counts = self.graph_masks.sum(1)
            self.graph_pools = bool(self.pools)
            ids, hs, masks, refs, lengths = [], [], [], [], []
            for pool in self.pools.values():
                atoms = self.geometry.atoms
                lengths.append(len(pool))
                for idx, h, mask, ref in pool:
                    ids.append((idx + self.joint_offset, idx + 1 + self.joint_offset))
                    hs.append(h)
                    masks.append(torch.nn.functional.pad(mask, (0, 0, 0, atoms - len(mask))))
                    refs.append(torch.nn.functional.pad(ref, (0, 0, 0, atoms - len(ref))))
            if self.graph_pools:
                self.pool_lengths = torch.tensor(lengths, device=self.device, dtype=torch.long)
                self.pool_offsets = torch.tensor(np.cumsum([0] + lengths[:-1]), device=self.device, dtype=torch.long)
                masks, refs = torch.stack(masks), torch.stack(refs)
                counts = masks.sum(1)
                self.fixed_response = _fixed_response(counts, lengths, self.group_weights)
                norm = (masks * refs.square().sum(-1, keepdim=True)).sum(1)
                self.pool_table = (torch.tensor(ids, device=self.device, dtype=torch.int32),
                                   torch.tensor(hs, device=self.device, dtype=self.dtype),
                                   masks, refs, counts, norm)

    def _cache(self, store, size, auxiliary, force_only=None):
        try:
            from .fast import Geometry, _check_inputs
            if force_only is None:
                force_only = auxiliary
            _check_inputs(self.model, store, None, size, auxiliary=auxiliary, force_only=force_only)
            return Geometry(self.model, store, force_only=force_only)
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

    def _prepare(self, root, spec, cfg, mode, validation=False, retain_structures=False):
        frames = read_qnep_xyz(str(root / spec["file"]))
        rc = max(cfg["cutoff_radial"], cfg["cutoff_angular"], cfg.get("zbl") or 0.)
        endpoints, used = [], set()
        terms = ("sr", "lr", "sr_ii", "lr_ii") if self.channels.intersection(("sr_ii", "lr_ii")) else ("sr", "lr")
        ss, count = np.zeros(4*len(terms)), np.zeros(4*len(terms), dtype=int)
        train = self.channels - self.logged
        r_sr = _positive(spec.get("r_sr", 5.5))
        axes = {}
        for pair in _pairs(spec["pairs"]):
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
            axes.setdefault((ids[0], j), []).append(u)
            if self.detail is not None:
                self.detail.add(len(endpoints), pos - pos[j], masks, cell, self.device, self.dtype)
            ref = (plus["forces"] - minus["forces"]) / (2*h)
            ss += masks.T @ np.sum(ref**2, axis=1)
            count += masks.sum(0).round().astype(int)
            self.pools.setdefault(names[j], []).append((len(endpoints), h, masks, ref))
            endpoints.extend((plus, minus))
        self.direction_summary = [
            dict(parent=i, ion=j, directions=len(v), rank=int(np.linalg.matrix_rank(v, tol=1e-6)))
            for (i, j), v in axes.items()]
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
        self.endpoints = endpoints
        structures = training_structures(endpoints, cfg, mode)
        if retain_structures:
            self.response_structures = [s.copy() for s in structures]
        self.responses = QNEPDataStore(structures,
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
                ix = torch.tensor(ids, device=self.device, dtype=torch.int32) + self.joint_offset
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

    def _responses(self, values, err, counts, fixed=None):
        if fixed is not None:
            divisor, active, denom = fixed
            mse = (self.scale * err / divisor).view(-1, 4)
            values.update(zip(_CHANNELS.values(), ((active * mse).sum(1) / denom).unbind()))
            return
        if self.group_weights is not None:
            combined = _weighted_responses(err, counts, self.scale, self.group_weights)
            values.update(zip(_CHANNELS.values(), combined.unbind()))
            return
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

    def packed_selection(self):
        if not self.graph_pools:
            return None, None
        index = self.graph_step.remainder(self.pool_lengths) + self.pool_offsets
        selected = tuple(x.index_select(0, index) for x in self.pool_table)
        ids = selected[0].reshape(-1)
        return ids, selected

    def packed_gradient(self, native_ids, native_active, pred, selection, lambda_f, lambda_e):
        with torch.enable_grad():
            forces = pred.detach().requires_grad_(True)
            leaves = {p: p.detach().requires_grad_() for p in self.model.parameters() if p.requires_grad} if self.iso is not None else {}
            n = native_ids.numel()
            loss = self.graph_loss(native_ids, native_active, {"forces": forces[:n]}, leaves or None,
                                   lambda_f, lambda_e, selected=selection, response_force=forces[n:])
            grads = torch.autograd.grad(loss, (forces, *leaves.values()), allow_unused=True) if loss.requires_grad else (None,) * (1 + len(leaves))
            return grads[0] if grads[0] is not None else torch.zeros_like(forces), tuple(zip(leaves, grads[1:]))

    def graph_loss(self, ids, active, out, parameters, lambda_f, lambda_e=1., selected=None, response_force=None):
        zero = out["forces"].new_zeros(())
        values = dict.fromkeys(_TERMS, zero)
        pending = {}
        if self.static:
            ix = ids.to(torch.long)
            mask = self.graph_masks.index_select(0, ix) * active.reshape(-1, 1, 1)
            target = self.native_geometry.targets["forces"].index_select(0, ix)
            counts = (self.graph_static_counts.index_select(0, ix) * active.reshape(-1, 1)).sum(0) if hasattr(self, "graph_static_counts") else mask.sum((0, 1))
            error = mask.flatten(0, 1).T @ (out["forces"] - target).square().sum(-1).reshape(-1)
            values["ion"], values["shell"] = self.static_values(error, counts, self.layer_weights)
            pending["static_counts"] = counts
        if self.graph_pools:
            if selected is None:
                _, selected = self.packed_selection()
            if response_force is None:
                response_ids = selected[0].reshape(-1)
                force = self.geometry.forward(response_ids, parameters=parameters, virial=False)["forces"]
            else:
                force = response_force
            _, h, masks, ref, pair_counts, pair_norm = selected
            pred = (force[0::2] - force[1::2]) / (2*h[:, None, None])
            stats = torch.stack(((pred-ref).square().sum(-1), (pred.detach()*ref).sum(-1)), dim=-1)
            err, cross = masks.transpose(1, 2).bmm(stats).sum(0).T
            norm, counts = pair_norm.sum(0), pair_counts.sum(0)
            pending.update(response_counts=counts.detach(), sse=err.detach(), cross=cross.detach(), norm=norm.detach())
            self._responses(values, err, counts, getattr(self, "fixed_response", None))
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
        if data and next(iter(data.values())).is_cuda:
            flat = torch.cat([v.reshape(-1) for v in data.values()]).cpu()
            parts = flat.split([v.numel() for v in data.values()])
            data = {k: x.view_as(v) for (k, v), x in zip(data.items(), parts)}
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
        if getattr(self, "validation_size", None) != batch_size:
            pairs = [pair for pool in self.pools.values() for pair in pool]
            self.validation_geometry = None
            self.validation_batches = None
            if getattr(self, "validation_cuda", False) and pairs:
                self.validation_geometry = self._cache(self.responses, 2*min(batch_size, len(pairs)), True)
            if self.validation_geometry is None:
                self.validation_batches = ValidationBatches(self.responses)
            self.validation_plan = []
            for start in range(0, len(pairs), batch_size):
                selected = pairs[start:start + batch_size]
                ids = [i for idx, *_ in selected for i in (idx, idx + 1)]
                sizes = [self.responses.natoms[i] for i in ids]
                if self.validation_geometry is not None:
                    ids = torch.tensor(ids, device=self.device, dtype=torch.int32)
                self.validation_plan.append((selected, ids, sizes))
            self.validation_size = batch_size
        self.records, self.n = {}, 0
        with torch.no_grad():
            for selected, ids, sizes in self.validation_plan:
                if self.validation_geometry is not None:
                    force = self.validation_geometry.forward(ids, virial=False)["forces"]
                    chunks = [row[:n] for row, n in zip(force.unbind(), sizes)]
                else:
                    batch = self.validation_batches(ids)
                    force = self.model.compute_properties_qnep(
                        batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
                        batch["batch_koff"], need_forces=True, need_virial=False,
                        backend=self.backend)["forces"]
                    chunks = force.split(sizes)
                for i, (idx, h, masks, ref) in enumerate(selected):
                    pred = (chunks[2*i] - chunks[2*i+1]) / (2*h)
                    if self.detail is not None:
                        self.detail.accumulate(idx, pred, ref)
                    stats = masks.T @ torch.stack(((pred-ref).square().sum(1),
                        (pred*ref).sum(1), ref.square().sum(1), torch.ones_like(ref[:, 0])), 1)
                    if self.n:
                        totals.add_(stats)
                    else:
                        totals = stats
                    self.n += 1
        if self.n:
            self.records = dict(zip(("sse", "cross", "norm", "response_counts"), totals.T))
        result = self.epoch_metrics()
        if self.detail is not None:
            result["detail"] = self.detail.finish()
        if "response_counts" in result:
            result["by_channel"] = response_groups(result, self.channels)
        return result


def response_groups(result, channels):
    """Name response mask columns and distinguish unobserved groups from zero error."""
    groups = {}
    for i, (label, term) in enumerate(_CHANNELS.items()):
        if term not in channels:
            continue
        groups[label] = {}
        for j, pair in enumerate(_II if term.endswith("_ii") else _GROUPS):
            idx = 4*i + j
            groups[label][pair] = dict(atoms=int(result["response_counts"][idx]),
                                       rmse=result["response_rmse"][idx],
                                       relative=result["response_relative"][idx],
                                       slope=result["slope"][idx])
    return groups


def validation_response(path, spec, cfg, model, store_val, backend, neighbor_mode, use_cuda=False):
    if not spec.get("channels"):
        raise ValueError("Validation channels must not be empty")
    val = IonLoss(path, dict(log_only=spec["channels"], response=spec), [], cfg,
                  model, store_val, backend, neighbor_mode, validation=True)
    val.validation_cuda = (use_cuda and val.device.type == "cuda" and val.dtype == torch.float32
                           and neighbor_mode == "compact")
    return val
