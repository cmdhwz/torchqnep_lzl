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


def write_parity_files(model: QNEPModel, store, out_dir: str, split: str,
                       lambdas: dict, batch_size: int = 8, cached_outputs=None) -> dict:
    """Write ``*_{split}.out`` files (GPUMD layout) and return RMSEs."""
    r = (_forward_all(model, store, batch_size) if cached_outputs is None
         else _cached_predictions(store, cached_outputs))
    os.makedirs(out_dir, exist_ok=True)

    np.savetxt(os.path.join(out_dir, f"energy_{split}.out"),
               np.stack([r["E_pred"], r["E_ref"]], axis=1), fmt="%.10f")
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
