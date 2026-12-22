"""Data handling for qNEP training.

Wraps :class:`torchnep.train.StreamDataStore` — which already batches frames,
builds neighbor lists (``compact`` mode keeps wrapped positions and cells, the
two things the Ewald sum needs) and caches the Chebyshev/angular basis — and
adds the qNEP-specific pieces:

* optional ``charge=`` labels (structure total charge; GPUMD default 0),
* ``bec`` per-atom columns are read so the file parser stays happy, but only
  the total charge enters the loss (GPUMD warns qNEP does not train on
  per-atom charges either),
* a reciprocal-space k-table per distinct cell.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import re
import shlex

import numpy as np
import torch

from torchnep.data import read_xyz
from torchnep.train import StreamDataStore
from .model import _Ewald


# ---------------------------------------------------------------------------
# xyz reading (adds the qNEP 'charge=' label on top of TorchNEP's reader)
# ---------------------------------------------------------------------------
def read_qnep_xyz(path: str, energy_key: str = "energy", residual_metadata: bool = False) -> List[Dict]:
    """Read extxyz and attach the structure-total ``charge`` (default 0)."""
    frames = read_xyz(path, energy_key=energy_key)
    with open(path) as f:
        lines = f.read().splitlines()
    charges: List[float] = []
    metadata = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        natoms = int(lines[i].split()[0])
        comment = lines[i + 1] if i + 1 < len(lines) else ""
        charges.append(_extract_charge(comment))
        if residual_metadata:
            fields = dict(token.split("=", 1) for token in shlex.split(comment) if "=" in token)
            metadata.append({k: fields[k] for k in ("pressure_nominal_GPa", "config_type", "case_id") if k in fields})
        i += natoms + 2
    if len(charges) != len(frames):
        raise RuntimeError(
            f"{path}: parsed {len(frames)} frames but found {len(charges)} "
            f"block headers — file may be malformed")
    for frame, q in zip(frames, charges):
        frame["charge"] = q
    if residual_metadata:
        for frame, meta in zip(frames, metadata):
            frame.update(meta)
    return frames


def _extract_charge(comment: str) -> float:
    match = re.search(r'(?:^|\s)[Cc]harge=([^\s]*)', comment)
    if match is None:
        return 0.0
    value = float(match.group(1).strip('"'))
    if not np.isfinite(value):
        raise ValueError("charge must be finite")
    return value


# ---------------------------------------------------------------------------
# k-table cache
# ---------------------------------------------------------------------------
class KTableCache:
    """Reciprocal k-vectors + |k|^-2 kernel factor, cached per cell."""

    def __init__(self, rc_radial: float, self_energy: bool = True,
                 num_types: int = 1):
        self.ewald = _Ewald(rc_radial, self_energy=self_energy,
                            num_types=num_types)
        self._cache: Dict[Tuple[float, ...], int] = {}
        self.tables: List[np.ndarray] = []
        self.num_k: List[int] = []

    def index(self, cell: np.ndarray) -> int:
        key = tuple(np.round(cell.reshape(-1), 6).tolist())
        idx = self._cache.get(key)
        if idx is None:
            tab = self.ewald._kpoints(cell, self.ewald.alpha,
                                      self.ewald.alpha_factor,
                                      self.ewald.ksq_max)
            idx = len(self.tables)
            self.tables.append(tab.astype(np.float32))
            self.num_k.append(tab.shape[0])
            self._cache[key] = idx
        return idx

    def as_tensors(self, device, dtype=torch.float32) -> Tuple[torch.Tensor, List[int]]:
        if not self.tables:
            return torch.zeros(0, 4, device=device, dtype=dtype), []
        return (torch.from_numpy(np.concatenate(self.tables)).to(device=device,
                                                                 dtype=dtype),
                list(self.num_k))


class ValidationBatches:
    """Retain a bounded prefix of immutable validation inputs, never predictions."""

    def __init__(self, store, limit=64 * 2**20):
        self.store = store
        self.batches = {}
        self.remaining = limit
        if store.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(store.device)
            self.remaining = min(limit, max(0, free - 768 * 2**20) // 8)

    def __call__(self, ids):
        key = tuple(ids)
        if key in self.batches:
            return self.batches[key]
        batch = self.store.collate(ids)
        if self.remaining:
            size = sum(v.untyped_storage().nbytes() for v in batch.values() if torch.is_tensor(v))
            if 0 < size <= self.remaining:
                self.batches[key] = batch
                self.remaining -= size
            else:
                self.remaining = 0
        return batch


class QNEPDataStore(StreamDataStore):
    """StreamDataStore that also knows each frame's k-table and total charge."""

    def __init__(self, structures, device, dtype, config: dict,
                 neighbor_mode: str = "compact"):
        # StreamDataStore MOVES the per-frame cells into its concatenated
        # tensors, so snapshot what the Ewald side needs first.
        cells = [np.asarray(s["cell"], dtype=np.float64).copy()
                 for s in structures]
        charges = [float(s.get("charge", 0.0)) for s in structures]
        has_bec = any("bec" in s for s in structures)
        super().__init__(structures, device, dtype, config=config,
                         neighbor_mode=neighbor_mode)
        self.has_charge_flag = bool(config["charge_mode"])
        self.charge = charges if self.has_charge_flag else [0.] * len(charges)
        if not self.has_charge_flag:
            self.has_bec = False
            self.max_nk = 0
            return
        self.has_bec = has_bec

        self.ktab_cache = KTableCache(config["cutoff_radial"],
                                      self_energy=(config["charge_mode"] == 3),
                                      num_types=config["num_types"])
        # k-table id per frame (constant, like the other per-frame arrays).
        self.kids: List[int] = []
        self.max_nk = 0
        for cell in cells:
            kid = self.ktab_cache.index(cell)
            self.kids.append(kid)
            self.max_nk = max(self.max_nk, self.ktab_cache.num_k[kid])
        # Mangle the buffer key per store so torch>=2.6 load_state_dict
        # checks never collide when a train and a validation store live in
        # the same model (the k-table is derived geometry, not trained state).
        self.ktab, self.num_k = self.ktab_cache.as_tensors(device, dtype)
        self.koff = np.concatenate([[0], np.cumsum(self.num_k)]).astype(np.int64)


    def collate(self, indices: List[int]) -> Dict:
        """Assemble one batch (base class does the generic part)."""
        return super().collate(indices)

    def _finalize(self, staged: Dict) -> Dict:
        """Add the qNEP pieces to a batch assembled by ``_assemble_cpu``.

        Overriding ``_finalize`` rather than ``collate`` is what makes the
        background prefetcher work: ``torchnep.train.iter_collated`` runs
        ``_assemble_cpu`` in a worker thread and calls ``_finalize`` on the
        consumer thread, so the k-table / charge tensors are attached on
        either path.  It also receives the frame indices the generic half
        carried in ``staged["idx_t"]``.
        """
        batch = super()._finalize(staged)
        indices = staged["idx_t"].tolist()

        dev = self.device
        natoms = self._nat[indices]
        offsets = np.concatenate([[0], np.cumsum(natoms)[:-1]])
        batch["struct_offsets"] = torch.from_numpy(offsets).to(dev, non_blocking=True)
        if not self.has_charge_flag:
            batch.update(ktab=None, ktab_off=None, batch_kidx=None, batch_koff=None,
                         charge=torch.zeros(len(indices), dtype=self.dtype, device=dev))
            return batch
        counts = [int(self.num_k[self.kids[i]]) for i in indices]
        batch["batch_koff"] = torch.tensor(counts, dtype=torch.int64).to(dev, non_blocking=True)
        # k-table slice per distinct CELL (not per frame).
        # ``ktab_off[s]`` is the offset of structure s's table inside this
        # batch's ``ktab``; structures with the same cell therefore share one
        # offset, which is what lets the Ewald sum evaluate them as one group
        # instead of one python-level pass per structure.
        sel = []
        seen: Dict[int, int] = {}
        offs = []
        pos_p = 0
        for i in indices:
            kid = self.kids[i]
            if kid not in seen:
                seen[kid] = pos_p
                tab = self.ktab[self.koff[kid]:self.koff[kid] + self.num_k[kid]]
                sel.append(tab)
                pos_p += tab.shape[0]
            offs.append(seen[kid])
        batch["ktab"] = (torch.cat(sel) if sel else
                         torch.zeros(0, 4, device=dev))
        batch["ktab_off"] = torch.tensor(offs, dtype=torch.int64).to(dev, non_blocking=True)
        # Ewald grouping needs the host integers we just used to build the batch.
        batch["_ewald_layout"] = (counts, natoms.tolist(), offs, offsets.tolist())
        # ``batch_kidx`` used to be a (max_nk, N) int64 table of per-column atom
        # indices -- 144 MB per batch at the 5 A cutoff (1943 k-vectors x 9273
        # atoms) copied host->device every step, purely so the Ewald could
        # gather positions through a ``(K, na)`` index.  The Ewald now works on
        # contiguous slices (``pos[a0:a0+na] @ kt.T``), so the table is gone.
        # The key is kept as ``None`` so older call sites stay compatible.
        batch["batch_kidx"] = None
        batch["charge"] = torch.tensor(
            [self.charge[i] for i in indices], dtype=self.dtype).to(dev, non_blocking=True)
        return batch


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def compute_energy_reference(structures: List[Dict],
                             type_names: List[str]) -> np.ndarray:
    """Least-squares per-element energy reference (eV/atom).

    GPUMD fits ``energy_reference`` the same way (weighted linear least
    squares on element counts, ``fit_nep_energy_reference``); the reference is
    subtracted from every frame's energy target, so the network only has to
    learn the residual.  Falls back to a per-element mean when the element
    counts are linearly dependent (e.g. a single composition).
    """
    type_index = {name: i for i, name in enumerate(type_names)}
    num_types = len(type_names)
    rows = np.zeros((len(structures), num_types))
    y = np.zeros(len(structures))
    w = np.zeros(len(structures))
    for k, s in enumerate(structures):
        na = s["natoms"]
        for sp in s["species"]:
            rows[k, type_index[sp]] += 1.0
        e = s.get("energy")
        if e is None:
            w[k] = 0.0
            continue
        y[k] = float(e) / na
        w[k] = float(s.get("weight", 1.0))
    sw = np.sqrt(w)
    A = rows / rows.sum(axis=1, keepdims=True) * sw[:, None]
    b = y * sw
    ref, *_ = np.linalg.lstsq(A, b, rcond=None)
    # Fall back for rank-deficient systems: per-element mean of the residuals.
    if not np.all(np.isfinite(ref)):
        ref = np.zeros(num_types)
    return ref


def compute_total_charge_residual(structure_charges, struct_idx, q_atoms,
                                  num_structures) -> torch.Tensor:
    """Per-structure ``sum_i q_i - Q_ref`` (GPUMD's RMSE_charge numerator)."""
    tot = torch.zeros(num_structures, dtype=q_atoms.dtype, device=q_atoms.device)
    tot.index_add_(0, struct_idx, q_atoms)
    return tot - structure_charges


def training_structures(frames, cfg, mode):
    # TorchNEP preprocessing retains energy, forces and virial but drops Q.
    structures = _build_structures(frames, cfg, mode)
    if cfg["charge_mode"]:
        for structure, frame in zip(structures, frames):
            if "charge" in frame:
                structure["charge"] = frame["charge"]
    return structures


def _build_structures(frames, cfg, mode):
    """Build compact lists in TorchNEP order without a dense N*N*images array."""
    from torchnep.train import preprocess_structures
    from torchnep.data import cutoff_pair_table, pair_cutoff_np, image_repeats
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        cKDTree = None
    if mode != "compact" or cKDTree is None:
        return preprocess_structures(frames, cfg, np.float64, mode=mode)

    # Tree queries return Python lists, so threads contend for the GIL.
    # Respect TorchNEP's worker limit and start method. Keep chunks small
    # because a compact neighbour list can be much larger than its frame.
    if len(frames) >= 64:
        from torchnep.train import _preproc_workers, make_preproc_pool
        count = min(16, _preproc_workers(), len(frames) // 8)
        if count > 1:
            blocks = [(frames[i:i+8], cfg, mode) for i in range(0, len(frames), 8)]
            with make_preproc_pool(count) as pool:
                parts = pool.starmap(_build_structures, blocks, chunksize=1)
            return [s for part in parts for s in part]

    radial, angular = cfg["cutoff_radial"], cfg["cutoff_angular"]
    cutoff = max(radial, angular)
    if cfg.get("cutoff_radial_per_type") is not None:
        radial = cutoff_pair_table(cfg["cutoff_radial_per_type"])
        angular = cutoff_pair_table(cfg["cutoff_angular_per_type"])

    # Use TorchNEP's wrapping, type lookup and label handling. Its dense
    # builder visits i, j, image in that order. The large-cell branch visits
    # images first, so restore that order after filtering the candidates.
    structures = preprocess_structures(frames, cfg, np.float64, n_workers=1, mode="on_the_fly")
    for idx, s in enumerate(structures):
        pos, cell = s["positions"], s["cell"]
        n = len(pos)
        repeats = image_repeats(np.linalg.inv(cell), cutoff)
        images = int(np.prod(np.array(repeats)*2+1))
        if n*images > 1_000_000:
            structures[idx] = preprocess_structures(
                [frames[idx]], cfg, np.float64, n_workers=1, mode=mode)[0]
            continue
        shifts = np.stack(np.meshgrid(*(np.arange(-r, r+1) for r in repeats),
                                      indexing="ij"), -1).reshape(-1, 3)
        points = (pos[:, None] + shifts @ cell).reshape(-1, 3)
        # Keep conservative bounds and apply the original strict distance
        # comparisons after the tree query, including on cutoff boundaries.
        radius = cutoff + max(1.0, cutoff)*1e-12
        keep = np.flatnonzero(((points >= pos.min(0)-radius) &
                               (points <= pos.max(0)+radius)).all(1))
        near = cKDTree(points[keep]).query_ball_point(pos, radius, return_sorted=True)
        i = np.repeat(np.arange(n), [len(row) for row in near])
        flat = keep[np.concatenate(near)]
        j, shift = np.divmod(flat, len(shifts))
        d = np.linalg.norm(points[flat]-pos[i], axis=1)
        if n*n*images >= 8_000_000:
            by_image = shift.argsort(kind="stable")
            i, j, d, shift = (x[by_image] for x in (i, j, d, shift))
        types = s["atom_types"]
        rad = (d > 1e-10) & (d < cutoff) & (d < pair_cutoff_np(radial, types, i, j))
        ang = d < pair_cutoff_np(angular, types, i, j)
        first = np.flatnonzero(rad & ang)
        order = np.concatenate((first, np.flatnonzero(rad & ~ang)))
        s.update(pair_i_rad=i[order].astype(np.int32), pair_j_rad=j[order].astype(np.int32),
                 shift_rad=shifts[shift[order]].astype(np.int8), n_ang=len(first))
        s["pair_i_ang"] = s["pair_i_rad"][:len(first)]
    return structures
