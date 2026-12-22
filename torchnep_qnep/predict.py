"""Prediction and GPUMD-style parity outputs for a trained qNEP model.

Writes the same files GPUMD's ``nep`` executable does when ``prediction 1`` is
set, so the user's existing plotting scripts (``plot_nep_results.py``,
``plt_train.py``) work unchanged:

    energy_{split}.out   2 cols  (predicted, reference)     eV/atom
    force_{split}.out    6 cols  (pred 3, reference 3)      eV/A
    virial_{split}.out  12 cols  (pred 6, reference 6)      eV/atom
    stress_{split}.out  12 cols  (pred 6, reference 6)      eV/A^3 -> GPa
    charge_{split}.out   1 col   predicted per-atom charge  e
"""

from __future__ import annotations

import os
import json
import heapq
import numpy as np
import torch

from .model import QNEPModel

__all__ = ["predict_qnep", "write_parity_files"]

_VIRIAL_6 = [0, 4, 8, 1, 5, 6]
EV_PER_A3_TO_GPa = 160.21766208


@torch.no_grad()
def _forward_all(model: QNEPModel, store, batch_size: int):
    model.eval()
    dtype, dev = store.dtype, store.device
    E_pred, E_ref = [], []
    F_pred, F_ref = [], []
    V_pred, V_ref, S_pred = [], [], []
    q_out = []
    for start in range(0, len(store.natoms), batch_size):
        idx = list(range(start, min(start + batch_size, len(store.natoms))))
        batch = store.collate(idx)
        out = model.compute_properties_qnep(
            batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
            batch["batch_koff"], need_forces=store.has_forces,
            need_virial=store.has_virial)
        na = batch["natoms"].to(dtype)
        vol = batch["volumes"].clamp(min=1e-9)

        E_pred.append((out["Etot"] / na).cpu().numpy())
        E_ref.append((batch["energy"] / na).cpu().numpy())
        if store.has_forces:
            F_pred.append(out["forces"].cpu().numpy())
            F_ref.append(batch["forces"].cpu().numpy())
        if store.has_virial:
            v_sys = torch.zeros(batch["num_structures"], 9, dtype=dtype,
                                device=dev)
            v_sys.index_add_(0, batch["struct_idx"], out["virial"])
            # GPUMD's layout for both files is
            #   columns 0-5   predicted xx yy zz xy yz zx
            #   columns 6-11  reference xx yy zz xy yz zx
            # (Fitness::output in main_gnep/fitness.cu), which is what
            # plt_train.py / plt_train_test.py slice as [:, 0:6] / [:, 6:12].
            v_pred = (v_sys[:, _VIRIAL_6] / na.unsqueeze(-1)).cpu().numpy()
            v_ref = (batch["virial"][:, _VIRIAL_6]
                     / na.unsqueeze(-1)).cpu().numpy()
            V_pred.append(np.concatenate([v_pred, v_ref], axis=1))
            # Stress in GPa, GPUMD's formula: total virial / volume * 160.2177
            # (PRESSURE_UNIT_CONVERSION); v_pred is already per atom.
            scale = (na / vol).unsqueeze(-1).cpu().numpy() * EV_PER_A3_TO_GPa
            S_pred.append(np.concatenate([v_pred * scale, v_ref * scale],
                                         axis=1))
        q_out.append(out["q"].cpu().numpy())
    return dict(E_pred=np.concatenate(E_pred), E_ref=np.concatenate(E_ref),
                F_pred=(np.concatenate(F_pred) if F_pred else None),
                F_ref=(np.concatenate(F_ref) if F_ref else None),
                V_pred=(np.concatenate(V_pred) if V_pred else None),
                S_pred=(np.concatenate(S_pred) if S_pred else None),
                q=np.concatenate(q_out))


def _cached_predictions(store, outputs):
    """Reuse the final evaluation in frame order, removing padded atoms."""
    e, q, f, v = zip(*outputs)
    na = store._nat_t.to(store.dtype)
    charge = torch.cat(q).cpu()
    padded = charge.ndim > 1
    valid = torch.arange(charge.size(1))[None] < na[:, None] if padded else None
    result = dict(E_pred=(torch.cat(e).cpu()/na).numpy(),
                  E_ref=(store._energy_t/na).numpy(),
                  F_pred=((torch.cat(f).cpu()[valid] if padded else torch.cat(f).cpu()).numpy() if store.has_forces else None),
                  F_ref=store._f_all.numpy() if store.has_forces else None,
                  q=(charge[valid] if padded else charge).numpy(),
                  V_pred=None, S_pred=None)
    if store.has_virial:
        both = torch.cat((torch.cat(v).cpu()[:, _VIRIAL_6],
                          store._v_all[:, _VIRIAL_6]), 1) / na[:, None]
        scale = na/store._vol_cpu.clamp(min=1e-9)*EV_PER_A3_TO_GPa
        result.update(V_pred=both.numpy(), S_pred=(both*scale[:, None]).numpy())
    return result


def _write_rows(path, data):
    """Same text as np.savetxt(fmt="%.10f"), with bounded formatting buffers."""
    columns = data.shape[1] if data.ndim == 2 else 1
    fmt = " ".join(["%.10f"] * columns) + "\n"
    with open(path, "w") as stream:
        for start in range(0, len(data), 2048):
            block = data[start:start + 2048]
            stream.write((fmt * len(block)) % tuple(block.ravel().tolist()))


def _write_residual_report(store, r, out_dir, split, top_k, frames):
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("residual_top_k must be a positive integer")
    if frames is None or len(frames) != len(store.natoms):
        raise ValueError("residual_frames must contain one frame per structure")
    groups = {"pressure_nominal_GPa": {}, "config_type": {}}
    elements, hardest_e, hardest_f = {}, [], []
    offset = 0
    for i, (n, frame) in enumerate(zip(store.natoms, frames)):
        n = int(n)
        e = float(r["E_pred"][i] - r["E_ref"][i]) if store.has_energy_flag[i] else None
        f = (r["F_pred"][offset:offset+n] - r["F_ref"][offset:offset+n]) if r["F_pred"] is not None and store.has_forces_flag[i] else None
        offset += n
        if e is not None and not np.isfinite(e) or f is not None and not np.isfinite(f).all():
            raise ValueError("non-finite residual")
        item = {"index": i}
        if "case_id" in frame:
            item["case_id"] = frame["case_id"]
        if e is not None:
            heapq.heappush(hardest_e, (abs(e), i, item))
            if len(hardest_e) > top_k:
                heapq.heappop(hardest_e)
        if f is not None:
            heapq.heappush(hardest_f, (float(np.sqrt(np.mean(f*f))), i, item))
            if len(hardest_f) > top_k:
                heapq.heappop(hardest_f)
        element_bins = [elements]
        for key, bins in groups.items():
            if key in frame:
                label = str(frame[key])
                if key == "pressure_nominal_GPa":
                    try:
                        pressure = float(label)
                    except ValueError:
                        pass  # Keep named groups such as "unknown".
                    else:
                        label = str(int(pressure)) if pressure.is_integer() else str(pressure)
                entry = bins.setdefault(label, [0.0, 0, 0.0, 0, {}])
                if e is not None:
                    entry[0] += e*e
                    entry[1] += 1
                if f is not None:
                    entry[2] += float(np.sum(f*f))
                    entry[3] += f.size
                    element_bins.append(entry[4])
        if f is not None:
            species = np.asarray(frame["species"])
            for name in np.unique(species):
                squared = np.square(f[species == name])
                total = float(squared.sum())
                z = float(squared[:, 2].sum())
                xy = float(squared[:, :2].sum())
                for target in element_bins:
                    stats = target.setdefault(str(name), [0.0, 0, 0.0, 0.0])
                    stats[0] += total
                    stats[1] += len(squared)
                    stats[2] += z
                    stats[3] += xy

    def overall(total, n, z, xy):
        return {"rmse": float(np.sqrt(total/(3*n))), "components": 3*n}

    def directions(total, n, z, xy):
        return {"rmse_z": float(np.sqrt(z/n)), "components_z": n,
                "rmse_xy": float(np.sqrt(xy/(2*n))), "components_xy": 2*n}

    def group_summary(e2, ne, f2, nf, by_element):
        return {"energy_rmse": float(np.sqrt(e2/ne)) if ne else None, "energy_frames": ne,
                "force_rmse": float(np.sqrt(f2/nf)) if nf else None, "force_components": nf,
                "force_by_element": {k: {**overall(*v), **directions(*v)}
                                     for k, v in by_element.items()}}

    result = {"force_by_element": {k: overall(*v) for k, v in elements.items()},
              "force_directions_by_element": {k: directions(*v) for k, v in elements.items()},
              "groups": {key: {k: group_summary(*v) for k, v in bins.items()}
                         for key, bins in groups.items()},
              "hardest_energy": [dict(item, error=error) for error, _, item in sorted(hardest_e, reverse=True)],
              "hardest_force": [dict(item, error=error) for error, _, item in sorted(hardest_f, reverse=True)]}
    with open(os.path.join(out_dir, f"residual_{split}.json"), "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


def write_parity_files(model: QNEPModel, store, out_dir: str, split: str,
                       lambdas: dict, batch_size: int = 8, cached_outputs=None,
                       residual_top_k=None, residual_frames=None) -> dict:
    """Write ``*_{split}.out`` files (GPUMD layout) and return RMSEs."""
    r = (_forward_all(model, store, batch_size) if cached_outputs is None
         else _cached_predictions(store, cached_outputs))
    os.makedirs(out_dir, exist_ok=True)

    if residual_top_k is not None:
        _write_residual_report(store, r, out_dir, split, residual_top_k, residual_frames)
    energy = np.stack([r["E_pred"], r["E_ref"]], axis=1)
    if hasattr(store, "energy_offsets"):
        energy = energy.astype(np.float64)
        offset = store.energy_offsets / np.asarray(store.natoms)
        energy[:, 0] += offset
        energy[:, 1] += offset * np.asarray(store.has_energy_flag)
    np.savetxt(os.path.join(out_dir, f"energy_{split}.out"), energy, fmt="%.10f")
    if model.charge_mode:
        _write_rows(os.path.join(out_dir, f"charge_{split}.out"), r["q"])
    if r["F_pred"] is not None:
        _write_rows(os.path.join(out_dir, f"force_{split}.out"),
                    np.concatenate([r["F_pred"], r["F_ref"]], axis=1))
    if r["V_pred"] is not None:
        np.savetxt(os.path.join(out_dir, f"virial_{split}.out"),
                   r["V_pred"], fmt="%.10f")
        np.savetxt(os.path.join(out_dir, f"stress_{split}.out"),
                   r["S_pred"], fmt="%.10f")

    rmse = {}
    em = np.asarray(store.has_energy_flag, dtype=bool)
    if em.any():
        rmse["rmse_e"] = float(np.sqrt(np.mean((r["E_pred"][em] - r["E_ref"][em]) ** 2)))
    fm = np.repeat(np.asarray(store.has_forces_flag, dtype=bool), store.natoms)
    if r["F_pred"] is not None and fm.any():
        rmse["rmse_f"] = float(np.sqrt(np.mean((r["F_pred"][fm] - r["F_ref"][fm]) ** 2)))
    vm = np.asarray(store.has_virial_flag, dtype=bool)
    if r["V_pred"] is not None and vm.any():
        # V_pred / S_pred hold [predicted | reference] side by side.
        pred, ref = r["V_pred"][vm, :6], r["V_pred"][vm, 6:]
        rmse["rmse_v"] = float(np.sqrt(np.mean((pred - ref) ** 2)))
    return rmse


def predict_qnep(model_path: str, data_file: str, output_dir: str = "prediction",
                 dtype: str = "float32", device=None) -> dict:
    """Predict with a saved qNEP ``nep.txt`` and write the parity files."""
    from .data import QNEPDataStore, read_qnep_xyz, training_structures
    from .model import load_qnep_txt

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dt = torch.float64 if dtype == "float64" else torch.float32
    model = load_qnep_txt(model_path, dtype=dt)
    model.to(dev).to(dt)
    # Reuse the config the loader reconstructed (keeps q_222 / q_1111 flags).
    cfg = dict(model.config)

    frames = read_qnep_xyz(data_file)
    structs = training_structures(frames, cfg, "compact")
    store = QNEPDataStore(structs, dev, dt, cfg, neighbor_mode="compact")
    return write_parity_files(model, store, output_dir, "train",
                              {"lambda_e": 1.0, "lambda_f": 1.0,
                               "lambda_v": 0.1, "lambda_q": 0.1})
