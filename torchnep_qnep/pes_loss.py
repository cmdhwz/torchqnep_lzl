"""BaTiS3 paired energy and generalized-force objectives.

Manifest indices address the unshuffled input stores; fixed anchors may name a
separate split. Energies are total eV, templates are unnormalised Angstrom.
"""
import json
import math
import random
import re
from collections import OrderedDict, defaultdict
from pathlib import Path

import torch


def energy_difference(a, b):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == b.ndim == 1 and a.shape == b.shape:
        return (a - b).sum()
    if isinstance(a, torch.Tensor) and a.ndim == 1:
        a = a.sum()
    if isinstance(b, torch.Tensor) and b.ndim == 1:
        b = b.sum()
    return a - b


class PESLoss:
    def __init__(self, config_path, raw_model, train_store, valid_store, backend):
        path = Path(config_path).resolve()
        self.config = json.loads(path.read_text(encoding="utf-8"))
        manifest = Path(self.config["manifest"])
        if not manifest.is_absolute():
            manifest = path.parent / manifest
        self.groups = json.loads(manifest.read_text(encoding="utf-8"))["groups"]
        self.train_only = self.config.get("train_only", False)
        self.holdout_only = self.config.get("holdout_only", False)
        if not isinstance(self.holdout_only, bool) or (self.train_only and self.holdout_only):
            raise ValueError("Invalid holdout_only setting")
        if not isinstance(self.train_only, bool):
            raise ValueError("train_only must be boolean")
        if self.train_only and (valid_store is not None or any(g["split"] != "train" for g in self.groups)):
            raise ValueError("train_only requires no validation store and only train groups")
        if self.holdout_only and (valid_store is None or any(g["split"] != "train" for g in self.groups)):
            raise ValueError("holdout_only requires a validation store and only train groups")
        if len({g["group_id"] for g in self.groups}) != len(self.groups):
            raise ValueError("Duplicate PES group_id")
        if int(self.config.get("cache_batches", 2)) < 1:
            raise ValueError("cache_batches must be positive")
        self.pairwise_energy = self.config.get("pairwise_energy", False)
        if not isinstance(self.pairwise_energy, bool):
            raise ValueError("pairwise_energy must be boolean")
        if self.pairwise_energy and getattr(raw_model, "forward_reference", None) is not None:
            raise ValueError("pairwise_energy requires centered energy references")
        self.model, self.backend = raw_model, backend
        self.stores = {"train": train_store, "valid": valid_store}
        self._reference_energy_diffs = {}
        self.rng = random.Random(self.config.get("seed", 0))
        self.coefficients = None
        self._cache = OrderedDict()
        self._templates = {}
        self._reference_proj = {}
        self.projection_mode = self.config.get("projection_mode", "total")
        if self.projection_mode not in ("total", "species_mean"):
            raise ValueError("Invalid projection_mode")
        self._species_templates = {}
        self._reference_species = {}
        if self.projection_mode == "species_mean":
            species_ids = [self.model.type_names.index(name) for name in ("Ba", "S")]
        for term in ("ang", "coop", "proj"):
            alpha, sigma = float(self.config["alpha_" + term]), float(self.config["sigma_" + term])
            if not math.isfinite(alpha) or alpha < 0 or not math.isfinite(sigma) or sigma <= 0:
                raise ValueError(f"Invalid alpha or sigma for {term}")
        for key, default in (("low_pressure_sigma_multiplier", 0), ("calibration_floor", 1)):
            value = float(self.config.get(key, default))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {key}")
        dtype_name = {torch.float32: "float32", torch.float64: "float64"}.get(train_store.dtype)
        if dtype_name is None or self.config.get("difference_dtype", dtype_name) != dtype_name:
            raise ValueError("difference_dtype must match the training store dtype (float32 or float64)")
        if valid_store is not None and valid_store.dtype != train_store.dtype:
            raise ValueError("validation and training store dtypes must match")
        for key, default, minimum in (("ramp_steps", 50, 0), ("groups_per_step", 1, 1),
                                      ("aux_every", 1, 1), ("eval_batch_size", 4, 1),
                                      ("cache_batches", 2, 1)):
            value = self.config.get(key, default)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"Invalid {key}")
        self.sample_counts = defaultdict(int)
        self.pools = {}
        for split in ("train", "valid"):
            for term in ("ang", "coop", "proj"):
                pool = defaultdict(lambda: defaultdict(list))
                for g in self.groups:
                    if g["split"] != split:
                        continue
                    if term in ("ang", "coop") and not g.get("energy_label_available", False):
                        continue
                    if term == "coop" and float(g["lambda"]) == 0:
                        continue
                    if term == "proj" and not g.get("projection_label_available", False):
                        continue
                    # Angular anchors are counted once per path, not per lambda.
                    p, key = str(float(g["pressure_GPa"])), g["path_id"]
                    if term == "ang" and pool[p][key]:
                        continue
                    pool[p][key].append(g)
                self.pools[split, term] = pool
        for term in ("ang", "coop", "proj"):
            if self.config["alpha_" + term] > 0 and not self.pools["train", term]:
                raise ValueError(f"No valid training PES pairs for {term}")
        energy_rows, energy_ids = [], []
        for g in self.groups:
            self._validate(g)
            if g.get("energy_label_available"):
                values = [float(self.stores[split].energy[idx]) for split, idx in self._refs(g)]
                energy_ids.append(g["group_id"])
                energy_rows.append(list(self._energy_diffs(values, 1000.0 / g["n_ti"]).values()))
            if g.get("projection_label_available"):
                dev, dtype = self.stores[g["split"]].device, self.stores[g["split"]].dtype
                templates, ref, species_templates, species_ref = [], [], [], []
                for angle in (60, 150):
                    d = torch.as_tensor(g[f"displacement_template_{angle}"], dtype=dtype)
                    name = f"state_{angle}"
                    store = self.stores[g.get(name + "_split", g["split"])]
                    idx = int(g[name + "_frame_id"])
                    ref.append((torch.as_tensor(store.forces[idx], dtype=dtype) * d).sum().to(dev) * (1000.0 / g["n_ti"]))
                    templates.append(d.to(dev))
                    if self.projection_mode == "species_mean":
                        start, end = store._nat_cum[idx:idx+2]
                        types = store._at_all[start:end]
                        masks = [(types == species_id).unsqueeze(1) for species_id in species_ids]
                        if any(not mask.any() for mask in masks):
                            raise ValueError(f"Missing Ba or S in {g['group_id']}")
                        ds = [d * mask for mask in masks]
                        species_templates.append([x.to(dev) for x in ds])
                        species_ref.append([(torch.as_tensor(store.forces[idx], dtype=dtype) * x).sum().to(dev) * (1000.0 / g["n_ti"]) for x in ds])
                self._templates[g["group_id"]] = templates
                self._reference_proj[g["group_id"]] = ref[0] - ref[1]
                if self.projection_mode == "species_mean":
                    self._species_templates[g["group_id"]] = species_templates
                    self._reference_species[g["group_id"]] = [a-b for a, b in zip(*species_ref)]
        if energy_rows:
            rows = torch.as_tensor(energy_rows, dtype=train_store.dtype, device=train_store.device)
            names = ("uang", "g60", "g150", "coop", "rel")
            self._reference_energy_diffs = {group_id: dict(zip(names, row.unbind()))
                                            for group_id, row in zip(energy_ids, rows.unbind())}
        # Identical pressure/path sets make reuse of the cooperative draw unbiased.
        a, c = self.pools["train", "ang"], self.pools["train", "coop"]
        self._reuse_ang = set(a) == set(c) and all(set(a[p]) == set(c[p]) for p in a)
        if self._reuse_ang:
            self._reuse_ang = all(
                self._refs(g)[:2] == self._refs(a[p][path][0])[:2]
                for p, paths in c.items() for path, groups in paths.items() for g in groups)

    def _validate(self, g):
        n, nt = int(g["natoms"]), int(g["n_ti"])
        if not math.isfinite(float(g["lambda"])) or not math.isfinite(float(g["pressure_GPa"])):
            raise ValueError("Non-finite PES pressure or lambda")
        if g["split"] == "train" and not (self.train_only or self.holdout_only):
            for key, value in g.items():
                if key.endswith("_case_id"):
                    case = str(value).lower()
                    if re.search(r"(?:^|[_-])(?:t|theta)?0?45(?:[_-]|$)|v[_-]?sc", case):
                        raise ValueError(f"Held-out case in training pair: {value}")
        if g["split"] not in ("train", "valid"):
            raise ValueError("Invalid PES split")
        if not (self.train_only or self.holdout_only) and g["split"] == "train" and any(abs(float(g["lambda"]) - x) < 1e-10 for x in (0.375, 0.875)):
            raise ValueError("Held-out lambda in training pair")
        if n <= 0 or nt <= 0:
            raise ValueError("Invalid atom or Ti count")
        for name in ("fixed_60", "fixed_150", "state_60", "state_150"):
            split = g.get(name + "_split", g["split"])
            if g["split"] == "train" and split != "train":
                raise ValueError("Training pair references validation data")
            store = self.stores.get(split)
            idx = int(g[name + "_frame_id"])
            if store is None or not 0 <= idx < store.n or store.natoms[idx] != n:
                raise ValueError(f"Invalid {name} frame in {g['group_id']}")
            if g.get("energy_label_available") and not store.has_energy_flag[idx]:
                raise ValueError(f"Missing energy in {g['group_id']}")
            if name.startswith("state") and g.get("projection_label_available") and not store.has_forces_flag[idx]:
                raise ValueError(f"Missing force in {g['group_id']}")
        if g.get("projection_label_available"):
            for angle in (60, 150):
                d = torch.as_tensor(g[f"displacement_template_{angle}"])
                if tuple(d.shape) != (n, 3) or not torch.isfinite(d).all():
                    raise ValueError(f"Invalid displacement template in {g['group_id']}")

    def _batch(self, split, indices):
        key = (split, tuple(indices))
        if key not in self._cache:
            self._cache[key] = self.stores[split].collate(indices)
            if len(self._cache) > self.config.get("cache_batches", 2):
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return self._cache[key]

    @staticmethod
    def _refs(g):
        names = ("fixed_60", "fixed_150", "state_60", "state_150")
        return [(g.get(k + "_split", g["split"]), int(g[k + "_frame_id"])) for k in names]

    def _predict(self, refs, need_force, batch_size=None):
        by_split = defaultdict(list)
        for split, idx in dict.fromkeys(refs):
            by_split[split].append(idx)
        energies, forces = {}, {}
        for split, indices in by_split.items():
            size = batch_size or len(indices)
            parts = [indices[start:start + size] for start in range(0, len(indices), size)]
            batches = (self._batch(split, part) for part in parts)
            for part, batch in zip(parts, batches):
                part_energies, part_forces = self._predict_batch(split, part, batch, need_force)
                energies.update(part_energies)
                forces.update(part_forces)
        return energies, forces

    def _predict_batch(self, split, indices, batch, need_force):
        """Predict an already collated batch and split outputs by frame."""
        store = self.stores[split]
        if len(indices) and store.device.type == "cuda" and store.dtype == torch.float32:
            n = int(store.natoms[indices[0]])
            if all(int(store.natoms[i]) == n for i in indices):
                batch = dict(batch, _physics_fixed_natoms=n)
        out = self.model.compute_properties_qnep(
            batch, batch['ktab'], batch['ktab_off'], batch['batch_kidx'], batch['batch_koff'],
            need_forces=need_force, need_virial=False, backend=self.backend)
        energies, forces, offset = {}, {}, 0
        for j, idx in enumerate(indices):
            n = self.stores[split].natoms[idx]
            if getattr(self, "pairwise_energy", False) and store.dtype == torch.float32:
                atoms = out["Ei"][offset:offset+n]
                energies[split, idx] = torch.cat((atoms, out["E_elec"][j:j+1]))
            else:
                energies[split, idx] = out["Etot"][j]
            if need_force:
                forces[split, idx] = out["forces"][offset:offset+n]
            offset += n
        return energies, forces

    @staticmethod
    def _energy_diffs(v, scale):
        a, b, c, d = v
        ab, ac, bd, cd = (energy_difference(x, y) for x, y in ((a, b), (a, c), (b, d), (c, d)))
        return {"uang": ab*scale, "g60": ac*scale, "g150": bd*scale,
                "coop": (ac-bd)*scale, "rel": cd*scale}

    def _from_predictions(self, g, energies, forces, need_force=False):
        refs = self._refs(g)
        scale = 1000.0 / g["n_ti"]
        ep = [energies[k] for k in refs]
        pred = self._energy_diffs(ep, scale)
        ref = dict(self._reference_energy_diffs.get(g["group_id"], {}))
        if need_force:
            templates = self._templates[g["group_id"]]
            pred["proj"] = ((forces[refs[2]] * templates[0]).sum() -
                            (forces[refs[3]] * templates[1]).sum()) * scale
            ref["proj"] = self._reference_proj[g["group_id"]]
            if self.projection_mode == "species_mean":
                projections = self._project_species(g, forces)
                for i, name in enumerate(("proj_Ba", "proj_S")):
                    pred[name] = projections[i]
                    ref[name] = self._reference_species[g["group_id"]][i]
        return pred, ref

    def _project_species(self, g, forces):
        refs, ds = self._refs(g), self._species_templates[g["group_id"]]
        scale = 1000.0 / g["n_ti"]
        return [((forces[refs[2]] * ds[0][i]).sum() -
                 (forces[refs[3]] * ds[1][i]).sum()) * scale for i in range(2)]

    def _values(self, g, need_force):
        energies, forces = self._predict(self._refs(g), need_force)
        return self._from_predictions(g, energies, forces, need_force)

    def _term_loss(self, g, term, pred, ref):
        name = {"ang": "uang", "coop": "coop", "proj": "proj"}[term]
        sigma = float(self.config["sigma_" + term])
        if float(g["pressure_GPa"]) in (0.0, 3.0):
            sigma *= float(self.config["low_pressure_sigma_multiplier"])
        if term == "proj" and self.projection_mode == "species_mean":
            return sum(((pred[k] - ref[k]) / sigma).square() for k in ("proj_Ba", "proj_S")) * 0.5
        return ((pred[name] - ref[name]) / sigma).square()

    def _loss(self, g, term):
        pred, ref = self._values(g, term == "proj")
        return self._term_loss(g, term, pred, ref)

    def _draw(self, term):
        pool = self.pools["train", term]
        pressures = list(pool)
        weights = [self._pressure_weight(p) for p in pressures]
        p = self.rng.choices(pressures, weights=weights, k=1)[0]
        path = self.rng.choice(list(pool[p]))
        g = self.rng.choice(pool[p][path])
        self.sample_counts[f"{term}:{p}"] += 1
        return g

    def _pressure_weight(self, p):
        weights = self.config["pressure_weights"]
        for key, value in weights.items():
            if float(key) == float(p):
                if not math.isfinite(float(value)) or float(value) <= 0:
                    raise ValueError("Pressure weights must be positive")
                return float(value)
        raise ValueError(f"Missing pressure weight: {p}")

    def draw_selection(self):
        count = int(self.config.get("groups_per_step", 1))
        if count < 1:
            raise ValueError("groups_per_step must be positive")
        active = {t: self.config["alpha_" + t] > 0 for t in ("ang", "coop", "proj")}
        selected = {t: [] for t in active}
        for _ in range(count):
            coop = self._draw("coop") if active["coop"] else None
            if coop is not None:
                selected["coop"].append(coop)
            if active["ang"]:
                if coop is not None and self._reuse_ang:
                    selected["ang"].append(coop)
                    self.sample_counts[f"ang:{float(coop['pressure_GPa'])}"] += 1
                else:
                    selected["ang"].append(self._draw("ang"))
            if active["proj"]:
                selected["proj"].append(self._draw("proj"))
        return selected

    def selection_refs(self, selected):
        refs = []
        for term, groups in selected.items():
            for g in groups:
                r = self._refs(g)
                refs.extend(r[2:] if term == "proj" else (r[:2] if term == "ang" else r))
        return list(dict.fromkeys(refs))

    def _predict_needed(self, refs, force_refs, batch_size=None, predictions=None):
        energies, forces = predictions if predictions is not None else ({}, {})
        force_refs = list(dict.fromkeys(force_refs))
        missing_force = [r for r in force_refs if r not in forces]
        if missing_force:
            e, f = self._predict(missing_force, True, batch_size)
            energies.update(e)
            forces.update(f)
        missing_energy = list(dict.fromkeys(r for r in refs if r not in energies))
        if missing_energy:
            e, _ = self._predict(missing_energy, False, batch_size)
            energies.update(e)
        return energies, forces

    def sample_losses(self):
        selected = self.draw_selection()
        refs = self.selection_refs(selected)
        force_refs = [r for g in selected["proj"] for r in self._refs(g)[2:]]
        energies, forces = self._predict_needed(refs, force_refs)
        return self.losses_from_predictions(selected, energies, forces)

    def _group_loss_from_predictions(self, g, term, energies, forces):
        r = self._refs(g)
        scale = 1000.0 / g["n_ti"]
        if term == "proj":
            if self.projection_mode == "species_mean":
                names = ("proj_Ba", "proj_S")
                pred = dict(zip(names, self._project_species(g, forces)))
                ref = dict(zip(names, self._reference_species[g["group_id"]]))
                return self._term_loss(g, term, pred, ref)
            d0, d1 = self._templates[g["group_id"]]
            val = ((forces[r[2]] * d0).sum() - (forces[r[3]] * d1).sum()) * scale
            ref = self._reference_proj[g["group_id"]]
        elif term == "ang":
            val = energy_difference(energies[r[0]], energies[r[1]]) * scale
            ref = self._reference_energy_diffs[g["group_id"]]["uang"]
        else:
            pred, truth = self._from_predictions(g, energies, forces)
            return self._term_loss(g, term, pred, truth)
        sigma = float(self.config["sigma_" + term]) * (float(self.config["low_pressure_sigma_multiplier"]) if float(g["pressure_GPa"]) in (0., 3.) else 1.)
        return ((val - ref) / sigma).square()

    def losses_from_predictions(self, selected, energies, forces):
        result = {}
        for term, groups in selected.items():
            vals = [self._group_loss_from_predictions(g, term, energies, forces) for g in groups]
            result[term] = torch.stack(vals).mean() if vals else self.model.q_scaler.new_zeros(())
        return result

    def selected_losses(self, split, terms):
        if split not in self.stores or self.stores[split] is None:
            raise ValueError(f"No {split} store")
        terms = tuple(dict.fromkeys(terms))
        if set(terms) - {"ang", "coop", "proj"}:
            raise ValueError("Unknown PES term")
        selected = {term: [g for groups in self.pools[split, term].values()
                           for path in groups.values() for g in path] for term in terms}
        refs = self.selection_refs(selected)
        force_refs = [r for g in selected.get("proj", []) for r in self._refs(g)[2:]]
        size = int(self.config.get("eval_batch_size", 16 if self.config.get("directed_config") else 4))
        if size < 1:
            raise ValueError("eval_batch_size must be positive")
        with torch.no_grad():
            energies, forces = self._predict_needed(refs, force_refs, size)
            values = {term: self._weighted_mean(split, term, lambda g: self._group_loss_from_predictions(g, term, energies, forces))
                      for term in terms}
            present = [term for term in terms if values[term] is not None]
            packed = torch.stack([values[term] for term in present]).cpu().tolist() if present else []
            result = dict.fromkeys(terms)
            result.update(zip(present, packed))
            return result

    def _mean(self, split, term):
        return self._weighted_mean(split, term, lambda g: self._loss(g, term))

    def _weighted_mean(self, split, term, value):
        pool = self.pools[split, term]
        if not pool:
            return None
        pressure_values, weights = [], []
        for p, paths in pool.items():
            pressure_values.append(torch.stack([
                torch.stack([value(g) for g in groups]).mean()
                for groups in paths.values()]).mean())
            weights.append(self._pressure_weight(p))
        return sum(v*w for v, w in zip(pressure_values, weights)) / sum(weights)

    def calibrate_components(self):
        with torch.no_grad():
            return {term: (float(self._mean("train", term)) if self.config["alpha_" + term] > 0 else 0.0) for term in ("ang", "coop", "proj")}

    def set_coefficients(self, native_loss, components):
        if self.coefficients is not None:
            raise RuntimeError("PES coefficients are already frozen")
        if not math.isfinite(native_loss) or native_loss <= 0:
            raise ValueError("Native calibration loss must be finite and positive")
        floor = float(self.config.get("calibration_floor", 1.0))
        if any(not math.isfinite(float(components[t])) or float(components[t]) < 0 for t in ("ang", "coop", "proj")):
            raise ValueError("Invalid PES calibration component")
        self.coefficients = {t: float(self.config["alpha_"+t])*native_loss / max(floor, float(components[t]))
                             for t in ("ang", "coop", "proj")}
        return self.coefficients

    def _manifest_identity(self):
        names = ("fixed_60", "fixed_150", "state_60", "state_150")
        return [(g["group_id"], g["split"], tuple((g.get(n + "_split", g["split"]),
                 int(g[n + "_frame_id"])) for n in names)) for g in self.groups]

    def state_dict(self):
        return {"config": self.config, "coefficients": self.coefficients,
                "manifest_identity": self._manifest_identity(),
                "rng_state": self.rng.getstate(), "sample_counts": dict(self.sample_counts)}

    def load_state_dict(self, state):
        if state["config"] != self.config:
            raise ValueError("PES checkpoint configuration differs")
        if "manifest_identity" in state and state["manifest_identity"] != self._manifest_identity():
            raise ValueError("PES checkpoint manifest differs")
        self.coefficients = state["coefficients"]
        self.rng.setstate(state["rng_state"])
        self.sample_counts = defaultdict(int, state.get("sample_counts", {}))

    def evaluation_refs(self):
        groups = [g for g in self.groups if g.get("energy_label_available") or
                  g.get("projection_label_available")]
        refs = {r for g in groups for r in self._refs(g)}
        force_refs = {r for g in groups if g.get("projection_label_available")
                      for r in self._refs(g)[2:]}
        return ({r for r in refs - force_refs if r[0] == "train"},
                {r for r in refs if r[0] == "valid"})

    def evaluate(self, split, predictions=None):
        if split not in self.stores or self.stores[split] is None:
            raise ValueError(f"No {split} store")
        groups = [g for g in self.groups if g["split"] == split and
                  (g.get("energy_label_available") or g.get("projection_label_available"))]
        refs = [r for g in groups for r in self._refs(g)]
        size = int(self.config.get("eval_batch_size", 16 if self.config.get("directed_config") else 4))
        if size < 1:
            raise ValueError("eval_batch_size must be positive")
        with torch.no_grad():
            force_refs = [r for g in groups if g.get("projection_label_available") for r in self._refs(g)[2:]]
            energies, forces = self._predict_needed(refs, force_refs, size, predictions)
            values = {g["group_id"]: self._from_predictions(g, energies, forces, bool(g.get("projection_label_available"))) for g in groups}
            for g in groups:
                if not g.get("energy_label_available"):
                    pred, ref = values[g["group_id"]]
                    values[g["group_id"]] = ({k: v for k, v in pred.items() if k.startswith("proj")}, {k: v for k, v in ref.items() if k.startswith("proj")})
            losses = {term: self._weighted_mean(split, term,
                      lambda g: self._term_loss(g, term, *values[g["group_id"]]))
                      for term in ("ang", "coop", "proj")}
            metrics, metric_values, errors = [], [], {"coop": [], "proj": []}
            if self.projection_mode == "species_mean":
                errors.update({"proj_Ba": [], "proj_S": []})
            for g in groups:
                pred, ref = values[g["group_id"]]
                metrics.append({"group_id": g["group_id"], "pressure_GPa": g["pressure_GPa"],
                                "path_id": g["path_id"], "lambda": g["lambda"],
                                "known_train_anchor": split == "valid" and any(r[0] == "train" for r in self._refs(g)[:2]),
                                "pred": dict.fromkeys(pred),
                                "ref": {k: float(v) for k, v in ref.items()}})
                for k, v in pred.items():
                    metric_values.append((metrics[-1]["pred"], k, v))
                if "coop" in pred and float(g["lambda"]) != 0:
                    errors["coop"].append((pred["coop"] - ref["coop"]).square())
                if "proj" in pred:
                    errors["proj"].append((pred["proj"] - ref["proj"]).square())
                    if self.projection_mode == "species_mean":
                        for k in ("proj_Ba", "proj_S"):
                            errors[k].append((pred[k] - ref[k]).square())
            rmse = {k: torch.stack(v).mean().sqrt() if v else None for k, v in errors.items()}
            diagnostics = {}
            if self.projection_mode == "species_mean":
                for name in ("proj_Ba", "proj_S", "proj"):
                    def component(g):
                        pred, ref = values[g["group_id"]]
                        sigma = float(self.config["sigma_proj"])
                        if float(g["pressure_GPa"]) in (0., 3.):
                            sigma *= float(self.config["low_pressure_sigma_multiplier"])
                        return ((pred[name] - ref[name]) / sigma).square()
                    mean = self._weighted_mean(split, "proj", component)
                    diagnostics["L_" + name] = mean
                    residuals = [values[g["group_id"]][0][name] - values[g["group_id"]][1][name] for g in groups if name in values[g["group_id"]][0]]
                    suffix = {"proj_Ba": "Ba", "proj_S": "S", "proj": "total"}[name]
                    diagnostics["mean_residual_" + suffix] = torch.stack(residuals).mean() if residuals else None
                    diagnostics["RMSE_delta_f_" + suffix] = rmse[name]
                diagnostics["L_proj_new"] = losses["proj"]
                diagnostics["L_proj_total_legacy"] = diagnostics.pop("L_proj")
            for target in (losses, rmse, diagnostics):
                metric_values.extend((target, k, v) for k, v in target.items() if v is not None)
            if metric_values:
                scalars = torch.stack([v for _, _, v in metric_values]).cpu().tolist()
                for (target, key, _), value in zip(metric_values, scalars):
                    target[key] = value
        return {"losses": losses, "metrics": metrics, "physical_rmse_meV_per_Ti": rmse, "projection_diagnostics": diagnostics,
                "counts": {t: sum(len(groups) for paths in self.pools[split, t].values() for groups in paths.values()) for t in ("ang", "coop", "proj")}}
