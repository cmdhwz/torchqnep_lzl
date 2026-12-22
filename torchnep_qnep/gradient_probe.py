"""Eager, full-strength gradient diagnostics; values do not change training weights."""
import copy
import math
import numbers
from collections import OrderedDict
from itertools import combinations
import torch
from torchnep.train import _VIRIAL_6


_NATIVE = ("E", "F", "V", "Q")


def validate_probe_mode(mode, terms):
    if mode not in ("basic", "physics", "full", "selected"):
        raise ValueError("invalid gradient_mode")
    if mode == "selected":
        if (not isinstance(terms, (list, tuple)) or not terms
                or any(not isinstance(t, str) or not t.strip() for t in terms)
                or len(set(terms)) != len(terms)):
            raise ValueError("gradient_terms must contain distinct nonempty names")
    elif terms is not None:
        raise ValueError("gradient_terms requires gradient_mode=selected")


def probe_gradients(model, store, order, batch_size, backend, lambdas, tw_t,
                    physics, ion, batches, targets, *, mode="full", terms=None, conflicts=False):
    validate_probe_mode(mode, terms)
    selected = set(terms) if mode == "selected" else None
    if mode == "basic":
        physics = ion = None
    if selected is not None:
        want_pes = any(t.startswith("pes_") for t in selected)
        want_directed = any(t.startswith("directed_") for t in selected)
        if not (want_pes or want_directed):
            physics = None
        if selected.isdisjoint({"ion", "shell", "sr", "lr", "sr_ii", "lr_ii", "iso"}):
            ion = None
    if batches <= 0 or batch_size <= 0:
        raise ValueError("batches and batch_size must be positive")
    targets = {} if targets is None else targets
    if any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v) or v < 0 for v in targets.values()):
        raise ValueError("targets must be finite and nonnegative")
    params = tuple(p for p in model.parameters() if p.requires_grad)
    aux = copy.copy(physics) if physics is not None else None
    if aux is not None:
        aux.geometry = None
        aux.pes = copy.copy(physics.pes)
        aux.pes._cache = OrderedDict()
        aux.pes.rng = copy.deepcopy(physics.pes.rng)
        aux.pes.sample_counts = copy.deepcopy(physics.pes.sample_counts)
        if selected is not None:
            if not want_directed:
                aux.directed = None
            if not want_pes:
                aux.pes.config = dict(aux.pes.config, alpha_ang=0, alpha_coop=0, alpha_proj=0)
    ions = copy.copy(ion) if ion is not None else None
    if ions is not None:
        ions.geometry = ions.native_geometry = None
        if selected is not None:
            if "iso" not in selected:
                ions.iso = None
            if selected.isdisjoint({"ion", "shell"}):
                ions.static = False
            if selected.isdisjoint({"sr", "lr", "sr_ii", "lr_ii"}):
                ions.pools = {}
        if ions.iso is not None:
            ions.iso = copy.copy(ions.iso)

    def gradient(value):
        if not value.requires_grad or not params:
            return ()
        grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
        return tuple(g.detach() if g is not None else None for g in grads)

    def combine(vectors):
        total = [None] * len(params)
        for vector in vectors:
            for i, g in enumerate(vector):
                if g is not None:
                    total[i] = g if total[i] is None else total[i] + g
        return total

    sums = {}
    dots = {}
    if conflicts:
        grams = {}
        active = set()
    n = 0
    def probe_batch(ci):
        b = store.collate(ci.tolist())
        out = model.compute_properties_qnep(b, b["ktab"], b["ktab_off"],
            b["batch_kidx"], b["batch_koff"], need_forces=store.has_forces,
            need_virial=store.has_virial, backend=backend)
        dt, dev = b["energy"].dtype, b["energy"].device
        na, fw = b["natoms"].to(dt), b["weight"]
        zero = b["energy"].new_zeros(())
        losses = dict.fromkeys(_NATIVE, zero)
        zero_keys = {k for k in _NATIVE if lambdas["lambda_" + k.lower()] == 0}
        elements = []
        if b["has_e"]:
            mask = b["energy_mask"].to(dt)
            losses["E"] = lambdas["lambda_e"] * (fw * (((out["Etot"] - b["energy"]) / na) * mask).square()).sum() / mask.sum()
        if store.has_forces and b["has_f"]:
            mask = b["force_mask"].to(dt)
            df = out["forces"] - b["forces"]
            if tw_t is not None:
                df = df * tw_t[b["atom_types"]].unsqueeze(-1)
            per_atom = fw[b["struct_idx"]] * mask * df.square().sum(-1)
            factor = lambdas["lambda_f"] / (3 * mask.sum())
            losses["F"] = factor * per_atom.sum()
            if mode in ("full", "selected"):
                for i, name in enumerate(model.type_names):
                    key = "force_" + name
                    if selected is None or key in selected:
                        elements.append(key)
                        losses[key] = factor * (per_atom * (b["atom_types"] == i)).sum()
                        if "F" in zero_keys:
                            zero_keys.add(key)
        elif mode in ("full", "selected") and store.has_forces:
            for name in model.type_names:
                losses["force_" + name] = zero
        if store.has_virial and b["has_v"]:
            ix = _VIRIAL_6
            mask = b["virial_mask"].to(dt)
            v = torch.zeros(b["num_structures"], 9, dtype=dt, device=dev)
            v.index_add_(0, b["struct_idx"], out["virial"])
            dv = ((v[:, ix] - b["virial"][:, ix]) / na[:, None]) * mask[:, None]
            losses["V"] = lambdas["lambda_v"] * (fw[:, None] * dv.square()).sum() / (6 * mask.sum())
        q = torch.zeros(b["num_structures"], dtype=dt, device=dev)
        q.index_add_(0, b["struct_idx"], out["q"])
        losses["Q"] = lambdas["lambda_q"] * (((q - b["charge"]) / na).square()).mean()
        if ions is not None:
            values = ions.terms(ci, b, out)
            ions._total(values, ions.pending, None, lambdas["lambda_f"], lambdas["lambda_e"])
            for k, v in values.items():
                weight = ions.weights[k] * lambdas["lambda_e" if k == "iso" else "lambda_f"]
                losses[k] = v * weight
                if weight == 0:
                    zero_keys.add(k)
            ions.step += 1
        if aux is not None:
            pes, directed = aux._fused_losses()
            losses.update({"pes_" + k: v * aux.pes.coefficients[k] for k, v in pes.items()})
            zero_keys.update("pes_" + k for k in pes if aux.pes.coefficients[k] == 0)
            if aux.directed is not None:
                losses.update({"directed_" + k: v * aux.directed.lambdas[k] for k, v in directed.items()})
                zero_keys.update("directed_" + k for k in directed if aux.directed.lambdas[k] == 0)
                for k, weight in aux.directed.lambdas.items():
                    if not weight:
                        losses.setdefault("directed_" + k, zero)
            aux.step += 1
        # Force components share the native denominator, including type weights.
        reuse_force = elements and len(elements) == len(model.type_names)
        gradients = {}
        remainder = zero
        for key, value in losses.items():
            if key == "F" and reuse_force:
                continue
            if selected is not None and key not in selected:
                if key in _NATIVE and key not in zero_keys:
                    remainder = remainder + value
                continue
            gradients[key] = () if key in zero_keys else gradient(value)
        if reuse_force:
            gradients["F"] = combine(gradients[k] for k in elements)
        native = combine([gradients[k] for k in _NATIVE if k in gradients] + [gradient(remainder)])
        if selected is not None and "F" not in selected:
            gradients.pop("F", None)
        products = {}
        if conflicts:
            names = tuple(sorted(k for k in gradients if k not in zero_keys and losses[k].requires_grad))
            active.update(names)
            if len(names) > 1 and params:
                # Reuse the same products for the native alignment and gradient norms.
                matrix = torch.stack([
                    torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                               for p, g in zip(params, vector)])
                    for vector in [*(gradients[k] for k in names), native]])
                full = matrix @ matrix.T
                gram = full[:-1, :-1]
                products = dict(zip((*names, "native"), zip(full.diagonal().unbind(), full[-1].unbind())))
                if names in grams:
                    grams[names].add_(gram)
                else:
                    grams[names] = gram
        gradients["native"] = native
        for key, grads in gradients.items():
            if key in products:
                norm2, dot = products[key]
            else:
                norm2 = sum((g.square().sum() for g in grads if g is not None), zero)
                dot = norm2 if key == "native" else sum((g.mul(h).sum() for g, h in zip(grads, native) if g is not None and h is not None), zero)
            sums[key] = sums.get(key, 0.0) + norm2
            dots[key] = dots.get(key, 0.0) + dot

    with torch.enable_grad():
        for start in range(0, min(len(order), batches * batch_size), batch_size):
            probe_batch(order[start:start + batch_size])
            n += 1
    if not n:
        raise ValueError("order must contain at least one structure")
    if selected is not None and selected - sums.keys():
        raise ValueError("unknown gradient_terms: " + ", ".join(sorted(selected - sums.keys())))
    unknown = set(targets) - sums.keys()
    if unknown:
        raise ValueError("unknown target terms: " + ", ".join(sorted(unknown)))
    keys = list(sums)
    stats = [sums[k] for k in keys] + [dots[k] for k in keys]
    packed = torch.stack(stats)
    if conflicts and grams:
        packed = torch.cat([packed, *(g.flatten() for g in grams.values())])
    packed = packed.cpu().tolist()
    values, dot_values = packed[:len(keys)], packed[len(keys):2 * len(keys)]
    if any(not math.isfinite(v) for v in packed):
        raise ValueError("nonfinite diagnostic gradient")
    norms = {k: math.sqrt(v / n) for k, v in zip(keys, values)}
    base = norms["native"]
    result = {}
    native_sum = values[keys.index("native")]
    for k, value, norm_sum, dot in zip(keys, norms.values(), values, dot_values):
        ratio = value / base if base else None
        target = float(targets[k]) if k in targets else None
        cosine = max(-1.0, min(1.0, dot / math.sqrt(norm_sum * native_sum))) if value and base else None
        result[k] = {"norm": value, "ratio": ratio, "cosine": cosine,
                     "multiplier": target / ratio if target is not None and ratio else None}
        if k.startswith("force_"):
            result[k]["type_weight_multiplier"] = (math.sqrt(result[k]["multiplier"])
                if result[k]["multiplier"] is not None else None)
    report = {"batches": n, "terms": result,
              "caveat": "Eager diagnostic; auxiliary losses use full strength before warmup. Multipliers are suggestions only."}
    if conflicts:
        norm2 = dict(zip(keys, values))
        products = {}
        offset = 2 * len(keys)
        for names in grams:
            for i, j in combinations(range(len(names)), 2):
                pair = names[i], names[j]
                products[pair] = products.get(pair, 0.) + packed[offset + i*len(names) + j]
            offset += len(names)**2
        report["conflicts"] = []
        for a, b in combinations(sorted(active), 2):
            denom = math.sqrt(norm2[a] * norm2[b])
            dot = products.get((a, b))
            cosine = max(-1., min(1., dot / denom)) if denom and dot is not None else None
            report["conflicts"].append({"a": a, "b": b, "cosine": cosine})
        report["caveat"] += " Negative cosine indicates opposing gradients. Each force_X is a component of F."
    return report
