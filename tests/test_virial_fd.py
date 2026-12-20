"""Regression tests: the model's virial must equal -dE/d(strain).

Three separate bugs used to break this, all of them only in the qNEP
electrostatic term (the TorchNEP short-range virial was always right):

1. ``_Ewald.forward`` wrote the reciprocal-space virial as
   ``-(2*sum(GSS)*I - sum GSS*akf*k k)`` and then multiplied by ``2*K_C``.
   The correct expression (identical to GPUMD's
   ``find_force_charge_long_range``) is ``sum(GSS)*I - sum GSS*akf*k k``,
   scaled by a single ``K_C``.
2. ``compute_properties_qnep`` added the *structure* Ewald virial to every
   atom, while ``out["virial"]`` is per atom and gets summed over the
   structure -> the electrostatic stress was multiplied by the atom count.
3. The qnep3 self-energy (``-K_C alpha/sqrt(pi) sum q^2``) was given a
   diagonal virial even though it does not depend on the cell.

The k-table lattice convention is covered too: ``_Ewald._kpoints`` took the
COLUMNS of the cell as lattice vectors while TorchNEP stores them as rows,
which is harmless for a cubic cell but wrong for any triclinic one.

Every check compares against a central finite difference of the total energy
under a strain applied to BOTH the cell and the positions, rebuilding the
neighbour list for each strained frame (the two mistakes that invalidated
earlier hand-rolled checks).
"""

import numpy as np
import pytest
import torch

torchnep_qnep = pytest.importorskip("torchnep_qnep")

from torchnep.train import preprocess_structures  # noqa: E402

from torchnep_qnep.data import QNEPDataStore  # noqa: E402
from torchnep_qnep.model import K_C_SP, QNEPModel, _Ewald  # noqa: E402


def _config(charge_mode):
    return {
        "type_names": ["Na", "F"],
        "num_types": 2,
        "charge_mode": charge_mode,
        "cutoff_radial": 4.0,
        "cutoff_angular": 3.0,
        "cutoff_radial_per_type": None,
        "cutoff_angular_per_type": None,
        "n_max_radial": 2,
        "n_max_angular": 2,
        "basis_size_radial": 2,
        "basis_size_angular": 2,
        "l_max": [2, 1, 0],
        "neuron": 4,
    }


CUBIC = np.diag([9.0, 9.0, 9.0])
TRICLINIC = np.array([[9.0, 0.0, 0.0],
                      [1.6, 8.7, 0.0],
                      [1.0, -1.3, 9.3]])


def _frame(cell, seed=0, natoms=12):
    rng = np.random.default_rng(seed)
    frac = rng.random((natoms, 3))
    pos = frac @ cell
    z = rng.random(natoms) * 0.4 - 0.2          # random velocities, unused
    return {
        "cell": np.array(cell, dtype=np.float64),
        "positions": pos,
        "species": ["Na"] * (natoms // 2) + ["F"] * (natoms - natoms // 2),
        "natoms": natoms,
        "energy": 0.0,
        "forces": np.zeros((natoms, 3)),
        "virial": np.zeros(9),
        "charge": 0.0,
        "Z": z,
    }


def _total_energy_and_virial(model, frames):
    structs = preprocess_structures(frames, model.config, np.float64,
                                    mode="compact")
    store = QNEPDataStore(structs, torch.device("cpu"), torch.float64,
                          model.config, neighbor_mode="compact")
    idx = list(range(len(frames)))
    batch = store.collate(idx)
    out = model.compute_properties_qnep(
        batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
        batch["batch_koff"], need_forces=True, need_virial=True)
    v = torch.zeros(len(frames), 9, dtype=torch.float64)
    v.index_add_(0, batch["struct_idx"], out["virial"].detach())
    return (out["Etot"].detach().numpy(),
            v.numpy().reshape(len(frames), 3, 3))


def _fd_virial(model, cell, h=2e-4, seed=0):
    """-dE/deps_ab by central differences, cell AND positions strained."""
    V = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            e = []
            for sgn in (+1.0, -1.0):
                M = np.eye(3)
                M[a, b] += sgn * h
                fr = _frame(cell, seed=seed)
                fr["cell"] = fr["cell"] @ M
                fr["positions"] = fr["positions"] @ M
                e.append(_total_energy_and_virial(model, [fr])[0][0])
            V[a, b] = -(e[0] - e[1]) / (2 * h)
    return V


@pytest.fixture(scope="module", params=[2, 3], ids=["qnep2", "qnep3"])
def model(request):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(1234)
        cfg = _config(request.param)
        m = QNEPModel(cfg)
        m.config = dict(cfg)
        with torch.no_grad():               # give the charge head a real signal
            for net in m.fitting_nets:
                net.w1[1].normal_(std=0.5 / np.sqrt(m.num_neurons))
        m.eval()
    finally:
        torch.set_default_dtype(prev)
    return m


@pytest.mark.parametrize("cell_id", ["cubic", "triclinic"])
def test_virial_matches_finite_difference(model, cell_id):
    cell = CUBIC if cell_id == "cubic" else TRICLINIC
    _, V_model = _total_energy_and_virial(model, [_frame(cell)])
    V_fd = _fd_virial(model, cell)
    err = np.abs(V_model[0] - V_fd).max()
    scale = max(np.abs(V_fd).max(), 1.0)
    assert err / scale < 1e-3, (
        f"virial mismatch {err:.3e} eV (scale {scale:.3f})\n"
        f"model:\n{V_model[0]}\nfinite difference:\n{V_fd}")


def test_kpoints_are_reciprocal_to_the_cell_rows():
    """k @ cell.T must be 2*pi * integer for the lattice vectors as ROWS."""
    for cell in (CUBIC, TRICLINIC):
        alpha = np.pi / 4.0
        tab = _Ewald._kpoints(cell, alpha, 0.25 / alpha ** 2,
                              (2 * np.pi * alpha) ** 2)
        assert tab.shape[0] > 0
        n = (tab[:, :3] @ cell.T) / (2 * np.pi)
        assert np.allclose(n, np.round(n), atol=1e-10), (
            f"k vectors are not dual to the cell rows:\n{n}")


def test_ewald_virial_vanishes_for_zero_charge(model):
    """q == 0 -> no k-space energy and no k-space virial (the qNEP2 case)."""
    cell = TRICLINIC
    fr = _frame(cell)
    structs = preprocess_structures([fr], model.config, np.float64,
                                    mode="compact")
    store = QNEPDataStore(structs, torch.device("cpu"), torch.float64,
                          model.config, neighbor_mode="compact")
    batch = store.collate([0])
    e = torch.zeros(1, dtype=torch.float64)
    q = torch.zeros(batch["N"], dtype=torch.float64)
    E, W = model.ewald(batch["positions"], q, batch["ktab"], batch["ktab_off"],
                       batch["batch_kidx"], batch["batch_koff"],
                       batch["struct_idx"], 1, batch["struct_offsets"],
                       batch["natoms"])
    assert abs(float(E)) < 1e-12
    assert float(W.abs().max()) < 1e-12


@pytest.mark.parametrize("backend", ["bmm", "mulsum"])
def test_contraction_backends_agree(model, backend):
    """``bmm`` / ``mulsum`` must reproduce the reference ``loop`` backend.

    The trainer used to hard-code ``loop``; the resolved default is now
    ``mulsum`` on CUDA (``torchnep.ops.resolve_backend``), so the alternative
    contractions are on the training path and have to be bit-comparable.
    """
    fr = _frame(CUBIC, seed=3)
    structs = preprocess_structures([fr], model.config, np.float64,
                                   mode="compact")
    store = QNEPDataStore(structs, torch.device("cpu"), torch.float64,
                          model.config, neighbor_mode="compact")
    batch = store.collate([0])

    def run(bk):
        out = model.compute_properties_qnep(
            batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
            batch["batch_koff"], need_forces=True, need_virial=True,
            backend=bk)
        v = torch.zeros(1, 9, dtype=torch.float64)
        v.index_add_(0, batch["struct_idx"], out["virial"].detach())
        return (out["Etot"].detach().numpy(), out["forces"].detach().numpy(),
                v.numpy(), out["q"].detach().numpy())

    ref = run("loop")
    got = run(backend)
    for name, a, b in zip(("E", "F", "V", "q"), ref, got):
        err = np.abs(a - b).max()
        scale = max(np.abs(a).max(), 1.0)
        assert err / scale < 1e-9, f"{backend}: {name} differs by {err:.2e}"
