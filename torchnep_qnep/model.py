"""qNEP model: NEP4 descriptors + latent charge head + reciprocal-space Ewald.

Mirrors GPUMD's ``model qnep3`` (``src/main_nep/nep_charge/nep_charge.cu``):

    E_total = sum_i F_i(D_i)                 # short-range NEP atomic energy
            + K_C * sum_k G(k) |S(k)|^2      # reciprocal-space Ewald (k-space)
            - K_C * (alpha/sqrt(pi)) * sum_i q_i^2   # self-energy (qnep3 only)

with the latent charges ``q_i = f_q(D_i)`` produced by the *second output row*
of the same one-hidden-layer tanh network that produces ``F_i``.

The defining feature (and the reason forces need special care): the charges
depend on the descriptors, which depend on positions.  With ``D_real,i =
dE_elec/dq_i`` the chain rule folds into the existing descriptor force sum as

    Fp_eff[d] = Fp[d] + charge_derivative[d] * (D_real - mean(D_real))

The mean is over the current structure because its total charge is fixed.
Ordinary NEP uses only the energy head and skips electrostatics.

The class subclasses :class:`torchnep.model.NEPModel`, so all descriptor
machinery, cached-basis powers, analytical forces, ZBL and neighbour lists are
the battle-tested TorchNEP implementations; only the network output layer, the
Ewald term and the model-file export differ.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from torchnep.model import NEPModel

def _grouped_pair(basis, pi, pj, atom_types, coefficients, derivative=None):
    types = coefficients.shape[0]
    pair = (atom_types[pi] * types + atom_types[pj]).long()
    counts = torch.zeros(types * types, dtype=torch.long, device=pair.device)
    counts.scatter_add_(0, pair, torch.ones_like(pair))
    order = pair.argsort()
    inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
    values = basis if derivative is None else torch.stack((basis, derivative), dim=1)
    groups = values[order].split(counts.tolist())
    result = torch.cat([group @ coeff.T for group, coeff in zip(groups, coefficients.flatten(0, 1).unbind())])
    result = result.index_select(0, inverse)
    return result if derivative is None else result.unbind(1)

# Coulomb constant in GPUMD's units: eV * Angstrom / e^2
K_C_SP = 14.399645
# Total-charge adjustment (GPUMD enforce_nep_total_charge) is a constant
# translation of every q_i for a neutral reference — it does not change any
# physical quantity of the model, so the trainer skips it.


class ChargeFittingNet(nn.Module):
    """Single-hidden-layer tanh net with TWO outputs: atomic energy and charge.

    GPUMD convention (``apply_ann_one_layer_charge``)::

        h      = tanh(q @ w0 - b0)
        E_i    = h @ w1_energy
        q_i    = h @ w1_charge          # NO output bias for the charge

    ``w1`` is stored as ``(2, num_neurons)``: row 0 = energy, row 1 = charge —
    the same layout as GPUMD's ``ann.w1`` block of ``2 * N1`` values.
    """

    def __init__(self, input_dim: int, num_neurons: int,
                 charge_init: float = 0.05):
        super().__init__()
        self.w0 = nn.Parameter(torch.empty(input_dim, num_neurons))
        self.b0 = nn.Parameter(torch.zeros(num_neurons))
        self.w1 = nn.Parameter(torch.empty(2, num_neurons))
        # Same init as FittingNet, then the charge row is drawn small but
        # NONZERO.  Zero would be a symmetric saddle: every term of
        # E_elec = K_C sum_k G|S|^2 - self*q^2 is quadratic in q, so dE/dq = 0
        # at q == 0 and the very first backward pass would leave the charge
        # weights untouched (GPUMD hits the same point and works around it by
        # re-running with ``flip_charge 1``; here the charges simply start
        # small).  Weight decay pulls them back toward q ~ 0, which is the
        # correct physical limit for a neutral, unpolarised structure.
        nn.init.normal_(self.w0, std=1.0 / np.sqrt(input_dim + num_neurons))
        nn.init.normal_(self.b0, std=1.0 / np.sqrt(input_dim + num_neurons))
        nn.init.normal_(self.w1, std=1.0 / np.sqrt(num_neurons + 1))
        with torch.no_grad():
            self.w1[1].normal_(std=charge_init / np.sqrt(num_neurons))

    def forward(self, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(q @ self.w0 - self.b0)
        return h @ self.w1[0], h @ self.w1[1]


class _Ewald(nn.Module):
    """Reciprocal-space Ewald sum for one batch of (already wrapped) structures.

    Parameters mirror the GPUMD training kernel ``find_force_charge_long_range``
    so the energies agree to float32 round-off:

    * ``alpha = pi / rc_radial`` (GPUMD's ``charge_para.alpha``)
    * half-space k vectors ``|k|^2 < (2 pi alpha)^2``
    * ``G(k) = 2 |2pi/det| / |k|^2 * exp(-|k|^2 / (4 alpha^2))``
    * ``E_k = K_C * sum_k G(k) |S(k)|^2``

    ``self_energy=True`` adds the qnep3 self term ``-K_C alpha/sqrt(pi) sum q^2``
    (set False for qnep2, which is k-space only).
    """

    def __init__(self, rc_radial: float, self_energy: bool = True,
                 num_types: int = 1, chunk: int = 8192):
        super().__init__()
        # Max atoms per Ewald group; bounds the (n_atoms, K) temporaries
        # (n_atoms*K floats each) at ~64 MB per tensor for the 5 A cutoff.
        self.chunk = chunk
        self.alpha = math.pi / rc_radial
        self.alpha_factor = 0.25 / (self.alpha * self.alpha)
        self.ksq_max = (2.0 * math.pi * self.alpha) ** 2
        self.self_energy = self_energy
        # Empty child so nn.Module accepts this as a submodule even when it
        # holds no parameters (it is pure geometry).
        self._anchor = nn.Parameter(torch.zeros(num_types), requires_grad=False)

    # -- k-vector construction (numpy, runs once per distinct box) -----------
    @staticmethod
    def _kpoints(box: np.ndarray, alpha: float, alpha_factor: float,
                 ksq_max: float) -> np.ndarray:
        """Half-space reciprocal vectors for one cell (GPUMD ``find_k_and_G``).

        ``box`` has the lattice vectors as ROWS (TorchNEP stores
        ``frame["cell"]`` that way, and ``frac @ cell`` wraps positions), so
        ``a1 = box[0]``.  Taking the COLUMNS instead gives the reciprocal
        lattice of the transposed cell: harmless for an orthorhombic cell
        (every training frame so far is cubic, 15.2 A) but wrong for any
        triclinic cell or for a cell that was deformed by a shear strain --
        i.e. exactly the NPT / stress-strain cases the virial is needed for.
        """
        a1, a2, a3 = box[0], box[1], box[2]
        det = float(np.dot(a1, np.cross(a2, a3)))
        two_pi_over_det = 2.0 * math.pi / det
        b1 = np.cross(a2, a3) * two_pi_over_det
        b2 = np.cross(a3, a1) * two_pi_over_det
        b3 = np.cross(a1, a2) * two_pi_over_det
        volume_k = (2.0 * math.pi) ** 3 / abs(det)

        def area(u, v):
            return float(np.linalg.norm(np.cross(u, v)))

        n1_max = int(alpha * 2.0 * math.pi * area(b2, b3) / volume_k)
        n2_max = int(alpha * 2.0 * math.pi * area(b3, b1) / volume_k)
        n3_max = int(alpha * 2.0 * math.pi * area(b1, b2) / volume_k)

        n1, n2, n3 = np.meshgrid(np.arange(0, n1_max + 1),
                                 np.arange(-n2_max, n2_max + 1),
                                 np.arange(-n3_max, n3_max + 1), indexing="ij")
        n1 = n1.ravel()
        n2 = n2.ravel()
        n3 = n3.ravel()
        # half space: skip n1 == 0, (n2 < 0 or (n2 == 0 and n3 <= 0))
        keep = ~((n1 == 0) & ((n2 < 0) | ((n2 == 0) & (n3 <= 0))))
        n1, n2, n3 = n1[keep], n2[keep], n3[keep]
        k = (n1[:, None] * b1[None, :] + n2[:, None] * b2[None, :]
             + n3[:, None] * b3[None, :])
        ksq = np.einsum("ij,ij->i", k, k)
        inside = ksq < ksq_max
        k, ksq = k[inside], ksq[inside]
        G = 2.0 * abs(two_pi_over_det) / ksq * np.exp(-ksq * alpha_factor)
        return np.concatenate([k, G[:, None]], axis=1)  # (K, 4)

    # -- forward ------------------------------------------------------------
    def forward(self, pos_wrapped: torch.Tensor, q: torch.Tensor,
                ktab: torch.Tensor, ktab_off: torch.Tensor,
                batch_kidx=None, batch_koff=None,
                struct_idx: torch.Tensor = None, num_structures: int = 0,
                struct_offsets: torch.Tensor = None,
                natoms: torch.Tensor = None,
                analytic_grads: bool = False, layout=None):
        """Reciprocal-space Ewald energy and its explicit (charge-fixed) virial.

        ``sr = sum_i q_i cos(k.r_i)`` and ``si = -sum_i q_i sin(k.r_i)`` follow
        GPUMD's ``find_structure_factor``.  Structure ``s`` owns the contiguous
        k-slice ``ktab[ktab_off[s] : ktab_off[s] + batch_koff[s]]``.

        The phase ``k.r_i`` is ONE ``(na, K) = pos @ kt.T`` matmul per
        structure.  The previous version gathered the atoms through a
        ``(K, na)`` index tensor (``batch_kidx``) and accumulated
        ``(kt[:, None, :] * pos[flat]).sum(-1)`` — that replicated every
        coordinate K~2000 times and dominated the step: 538M gathered /
        multiplied elements per batch, visible in the profiler as
        ``indexing_backward`` (39 ms) + ``indexFuncLargeIndex`` (14 ms) at
        batch 32.  ``batch_kidx`` therefore stays in the signature only for
        backward compatibility with existing call sites and is ignored.

        Returns ``(energy, virial)`` normally, or
        ``(energy, virial, dE/dq, -dE/dr)`` when ``analytic_grads`` is set —
        the two derivatives GPUMD computes inside its kernels, written out by
        hand so the training step does not need a second autograd sweep over
        this term.
        """
        dtype, device = q.dtype, q.device
        total = torch.zeros(num_structures, dtype=dtype, device=device)
        virial = torch.zeros(num_structures, 9, dtype=dtype, device=device)
        dEdq = (torch.zeros_like(q) if analytic_grads else None)
        dEdr = (torch.zeros(q.shape[0], 3, dtype=dtype, device=device)
                if analytic_grads else None)
        two_alpha_factor = 2.0 * self.alpha_factor
        eye = torch.eye(3, dtype=dtype, device=device)

        # NOTE: the loop stays inside the ambient grad mode on purpose.  The
        # energy must remain attached to the charges (the energy loss
        # backpropagates through it), and the analytic D_real / explicit force
        # below are themselves differentiable w.r.t. the network weights.  What
        # analytic_grads removes is the SECOND autograd sweep over positions.
        # Streaming path: transfer the short metadata vectors in bulk.
        # int(cuda_tensor[s]) synchronizes the device once per structure.
        if layout is not None:
            koff_l, natoms_l, table_offsets, atom_offsets = layout
        else:
            koff_l = batch_koff.tolist()
            natoms_l = [int(n) for n in natoms.tolist()]
            table_offsets = ktab_off.tolist()
            atom_offsets = struct_offsets.tolist()
        # Structures that share a cell share their k-table (``ktab_off`` is
        # deduplicated per cell in the data store), so they are evaluated as
        # ONE group: a single (n_g, K) phase matrix and ~25 kernels instead of
        # ~20 kernels per structure (32 structures = 770 launches, which made
        # the Ewald CPU-bound at 18-40 ms/step).  ``EwaldChunk`` bounds the
        # group's atom count so the (n_g, K) temporaries stay small.
        groups: Dict[int, List[int]] = {}
        for s in range(num_structures):
            if koff_l[s] == 0:
                continue        # non-periodic structure: no k-space term
            groups.setdefault(table_offsets[s], []).append(s)

        for k0, members in groups.items():
            nk = koff_l[members[0]]
            kt = ktab[k0:k0 + nk, :3].to(dtype)                # (K, 3)
            G = ktab[k0:k0 + nk, 3].to(dtype)                  # (K,)
            ksq = (kt * kt).sum(-1).clamp(min=1e-30)           # (K,)
            akf = (two_alpha_factor + 2.0 / ksq)               # (K,)
            starts = [atom_offsets[s] for s in members]
            ns = [natoms_l[s] for s in members]

            i = 0
            while i < len(members):
                j, tot = i, 0
                while j < len(members) and (j == i or tot + ns[j] <= self.chunk):
                    tot += ns[j]
                    j += 1
                sub, st_i, n_i = members[i:j], starts[i:j], ns[i:j]
                i = j
                gs = len(sub)
                a_lo, a_hi = st_i[0], st_i[-1] + n_i[-1]
                # Structures are stored contiguously, so a chunk of consecutive
                # members is usually one contiguous atom span: slice instead of
                # gathering (a chunk spanning k frames used to cost k-1
                # ``torch.cat`` + one indexFuncLargeIndex gather -- measured
                # 4.4 ms/step of ``CatArrayBatchedCopy`` at batch 32).
                contiguous = a_hi - a_lo == tot
                if contiguous:
                    pos_g = pos_wrapped[a_lo:a_hi]             # (n_g, 3) view
                    q_g = q[a_lo:a_hi]                         # (n_g,)
                    atoms = torch.arange(a_lo, a_hi, device=device)
                else:
                    atoms = torch.cat([torch.arange(a, a + n, device=device)
                                       for a, n in zip(st_i, n_i)])
                    pos_g = pos_wrapped[atoms]
                    q_g = q[atoms]
                sid = torch.repeat_interleave(
                    torch.arange(gs, device=device),
                    torch.tensor(n_i, device=device), output_size=tot)
                kr = pos_g @ kt.t()                            # (n_g, K)
                cos_kr, sin_kr = torch.cos(kr), torch.sin(kr)
                # structure factor: sum over the atoms OF EACH structure
                qc = q_g.unsqueeze(-1)
                sr = torch.zeros(gs, nk, dtype=dtype, device=device).index_add(
                    0, sid, qc * cos_kr)                       # (gs, K)
                si = torch.zeros(gs, nk, dtype=dtype, device=device).index_add(
                    0, sid, -(qc * sin_kr))                    # (gs, K)
                GSS = G * (sr * sr + si * si)                  # (gs, K)
                idx_s = torch.tensor(sub, device=device)
                total = total.index_add(0, idx_s, GSS.sum(1))

                wk = GSS.unsqueeze(-1) * akf[None, :, None] * kt[None]  # (gs,K,3)
                # V_ab = -dE/deps_ab (verified against finite differences of
                # E_elec; see tests/test_virial_fd.py).  The prefactor 1/det
                # contributes -E, while k -> (1+eps)^{-T} k and the
                # exp(-k^2/4a^2) factor contribute +2/k^2 and +2*alpha
                # respectively, all applied to k_a k_b.  GPUMD's
                # find_force_charge_long_range writes the same combination:
                #     virial_ab = sum_k GSS * [delta_ab - (2/k^2+2alpha) k_a k_b]
                w = (GSS.sum(1)[:, None, None] * eye
                     - wk.transpose(1, 2) @ kt)                # (gs, 3, 3)
                virial = virial.index_add(0, idx_s, w.reshape(gs, 9))

                if analytic_grads:
                    # dE_k/dq_i = 2K_C sum_k G (sr cos(kr_i) - si sin(kr_i))
                    # F_i = -dE_k/dr_i = 2K_C q_i sum_k G k (sr sin + si cos)
                    # (matches GPUMD's find_force_charge_long_range:
                    #  imag_term = G(S_real sin(kr) + S_imag cos(kr)))
                    sr_at = sr.index_select(0, sid)            # (n_g, K)
                    si_at = si.index_select(0, sid)
                    gk = G * (sr_at * cos_kr - si_at * sin_kr)  # (n_g, K)
                    dEdq = dEdq.index_add(0, atoms, gk.sum(1))
                    ft = G * (sr_at * sin_kr + si_at * cos_kr)  # (n_g, K)
                    fi = ft @ kt * q_g.unsqueeze(-1)            # (n_g, 3)
                    dEdr = dEdr.index_add(0, atoms, fi)

        total = K_C_SP * total
        # G already folds in the factor 2 that turns the half-space k-sum into
        # the full one, so the energy and the virial both carry only one factor
        # of K_C_SP (exactly like GPUMD, which writes
        # ``g_pe += K_C_SP * temp_energy_sum`` and
        # ``g_virial += K_C_SP * temp_virial_sum`` side by side).
        virial = K_C_SP * virial
        if analytic_grads:
            dEdq = 2.0 * K_C_SP * dEdq
            dEdr = 2.0 * K_C_SP * dEdr

        # --- self-energy (qnep3): -K_C alpha/sqrt(pi) sum q_i^2 -------------
        # This term is a constant of the cell (alpha is fixed by rc_radial and
        # the sum runs over charges only), so it has NO virial: dE_self/deps=0.
        # GPUMD's find_charge_self_energy likewise accumulates only energy and
        # D_real, never g_virial.  Adding -delta_ab*E_self here (the old code
        # did) shifts every diagonal by e_self and is caught by the
        # finite-difference virial test.
        if self.self_energy:
            q2 = torch.zeros(num_structures, dtype=dtype, device=device)
            q2 = q2.index_add(0, struct_idx, q * q)
            e_self = K_C_SP * self.alpha / math.sqrt(math.pi) * q2
            total = total - e_self
            if analytic_grads:
                # dE_self/dq_i = -2 K_C alpha/sqrt(pi) q_i ; no r dependence
                dEdq = dEdq - (2.0 * K_C_SP * self.alpha / math.sqrt(math.pi)
                               * q)

        if analytic_grads:
            return total, virial, dEdq, dEdr
        return total, virial


class QNEPModel(NEPModel):
    """NEP4 descriptors + latent charges + qnep2/qnep3 electrostatics.

    Parameters
    ----------
    config : dict
        Output of :func:`torchnep.data.parse_nep_in`, plus the qNEP-specific
        keys this package adds (see :mod:`torchnep_qnep.parse`):
        ``charge_mode`` (0, 2 or 3).
    """

    @property
    def forward_reference(self):
        return None if getattr(self, "_centered_reference", False) else self.energy_reference

    CHARGE_MODE_NAME = {0: "nep", 2: "qnep2", 3: "qnep3"}

    def __init__(self, config: dict):
        super().__init__(config)
        self.b1.requires_grad_(False)
        charge_mode = int(config.get("charge_mode", 3))
        if charge_mode not in self.CHARGE_MODE_NAME:
            raise ValueError(
                f"charge_mode {charge_mode} not supported by torchnep_qnep "
                f"(implemented: 0 = nep, 2 = qnep2, 3 = qnep3)")
        self.charge_mode = charge_mode
        self.model_name = self.CHARGE_MODE_NAME[charge_mode]

        if not charge_mode:
            # Keep NEPModel's one-output fitting networks and shared bias.
            self.register_buffer("energy_reference", torch.zeros(self.num_types))
            return

        # Replace the energy-only nets with the dual-output (E, q) nets.
        # ``charge_init`` breaks the q == 0 symmetry point (see ChargeFittingNet).
        charge_init = float(config.get("charge_init", 0.05))
        self.fitting_nets = nn.ModuleList([
            ChargeFittingNet(self.dim, self.num_neurons, charge_init=charge_init)
            for _ in range(self.num_types)
        ])
        # GPUMD qNEP globals: sqrt(epsilon_inf) (BEC scaling) and the shared
        # energy output bias.  Both occupy slots in the ``@ parameters`` block.
        # sqrt_epsilon_inf only rescales the Born effective charges, and qNEP
        # (like GPUMD) does not train BEC from the latent charges — it appears
        # in no loss term.  Keeping it frozen (requires_grad=False) also means
        # every trainable parameter reaches the loss on every step, which lets
        # DDP run without ``find_unused_parameters`` (that flag makes DDP walk
        # the whole autograd graph each iteration).
        self.sqrt_epsilon_inf = nn.Parameter(torch.tensor(2.0),
                                             requires_grad=False)
        self.ewald = _Ewald(self.rc_radial,
                            self_energy=(charge_mode == 3))

        # Per-element energy reference (GPUMD ``energy_reference``), fitted by
        # the trainer.  ``b1`` stays the residual shared bias, as in GPUMD.
        self.register_buffer("energy_reference",
                             torch.zeros(self.num_types), persistent=True)
        # Re-register the descriptor scaler under this class so its device and
        # dtype follow the model (NEPModel registered an identically shaped
        # buffer; this replaces it with a clean one at the same dim).
        self.q_scaler = torch.ones(self.dim)

    # ------------------------------------------------------------------
    # Budget
    # ------------------------------------------------------------------
    def num_qnep_parameters(self) -> int:
        """Size of the ``@ parameters`` block (must match GPUMD's layout)."""
        heads = 2 if self.charge_mode else 1
        ann = self.num_types * self.num_neurons * (self.dim + 1 + heads) + heads
        c2 = (self.n_max_radial + 1) * (self.basis_size_radial + 1)
        c3 = ((self.n_max_angular + 1) * (self.basis_size_angular + 1)
              if self.c_param_3 is not None else 0)
        return ann + self.num_types * self.num_types * (c2 + c3)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def _nep_short_range(self, batch, descriptors, need_forces: bool):
        """Descriptor -> (per-atom E, per-atom q, dE/dq, Fp_eff, forces, virial).

        Reuses :mod:`torchnep.ops` exactly like ``NEPModel._cached_core`` —
        the only change is the extra charge head: the analytic-force routine
        reads ``Fp[:, :dim_r]`` (radial) and ``_angular_weight(Fp, ...)``
        (angular), so adding the charge contribution INTO those slices of a
        local copy is all it takes to apply ``Fp_eff = Fp + q_deriv * D_real``.
        """
        from torchnep import ops   # local import: keeps module import light

        q_raw = descriptors                                  # (N, dim)
        q_scaled = q_raw * self.q_scaler

        T = self.num_types
        at = batch["atom_types"]
        w0s = torch.stack([n.w0 for n in self.fitting_nets])      # (T, D, H)
        b0s = torch.stack([n.b0 for n in self.fitting_nets])      # (T, H)
        w1s = torch.stack([n.w1 for n in self.fitting_nets])      # (T, 2, H)
        if torch.is_inference_mode_enabled():
            W0 = w0s.index_select(0, at)
            B0 = b0s.index_select(0, at)
            W1 = w1s.index_select(0, at).view(-1, 2 if self.charge_mode else 1, self.num_neurons)
        else:
            oh = torch.nn.functional.one_hot(at, T).to(q_scaled.dtype)  # (N, T)
            W0 = (oh @ w0s.reshape(T, -1)).view(-1, self.dim, self.num_neurons)
            B0 = oh @ b0s
            W1 = (oh @ w1s.reshape(T, -1)).view(-1, 2 if self.charge_mode else 1, self.num_neurons)

        h = torch.tanh(torch.bmm(q_scaled.unsqueeze(1), W0).squeeze(1) - B0)
        w1_e = W1[:, 0]
        if not self.charge_mode:
            energy = (h * w1_e).sum(-1)
            fp = None
            if need_forces:
                slope = w1_e * (1.0 - h * h)
                fp = torch.bmm(W0, slope.unsqueeze(-1)).squeeze(-1) * self.q_scaler
            return energy, torch.zeros_like(energy), None, fp, w1_e, None
        w1_q = W1[:, 1]
        Ei = (h * w1_e).sum(-1)
        qi = (h * w1_q).sum(-1)
        if not need_forces:
            return Ei, qi, None, None, w1_e, w1_q
        # d(E_i)/d(descr) and d(q_i)/d(descr), each (N, dim), q_scaler absorbed
        Fp = torch.bmm(W0, (w1_e * (1.0 - h * h)).unsqueeze(-1)).squeeze(-1)
        qp = torch.bmm(W0, (w1_q * (1.0 - h * h)).unsqueeze(-1)).squeeze(-1)
        Fp = Fp * self.q_scaler
        qp = qp * self.q_scaler
        return Ei, qi, qp, Fp, w1_e, w1_q

    def compute_properties_qnep(self, batch, ktab, ktab_off, batch_kidx,
                                batch_koff, need_forces=True,
                                need_virial=False, backend="auto", relative_energy=False):
        """Energy / forces / virial / charges for one collated batch.

        ``backend`` selects TorchNEP's type-pair contraction (see
        ``torchnep.ops.resolve_backend``).  The default is now ``"auto"``:
        on CUDA that resolves to ``"mulsum"`` (ntypes <= 32) or ``"bmm"``,
        which matters far more than it sounds like.  The old default was
        ``"loop"``, which does ~O(ntypes**2) python iterations with a
        ``mask.any()`` *and* a boolean-mask gather per pair -- on a 6-element
        qNEP that is ~290 device synchronisations and 23k kernel launches per
        step, so the step is CPU/sync bound (measured 755 ms vs 176 ms for
        mulsum at batch 32 on a shared GPU, 165 ms vs ~120 ms on an idle
        one).  Every synchronisation also waits for whatever else is on the
        card, so ``loop`` collapses whenever an MD job runs alongside.
        """
        need_forces = need_forces or need_virial
        from torchnep import ops
        if backend == "auto":
            backend = ops.resolve_backend(
                "auto", num_types=self.num_types,
                device_type=self.q_scaler.device.type)

        dtype = self.q_scaler.dtype
        device = self.q_scaler.device
        N = batch["N"]

        cache_enabled = getattr(self, "physics_cached_derivatives", False)
        use_grouped_pairs = (cache_enabled and device.type == "cuda" and dtype == torch.float64
                             and backend == "mulsum" and self.num_types <= 3)
        use_derivative_cache = (cache_enabled and device.type == "cuda" and need_forces
                                and backend == "mulsum")
        gnp_rad = gnp_ang = None
        with torch.enable_grad():
            out = ops.compute_descriptors_cached(
                batch["fk_rad"], batch["fk_ang"], batch["blm"],
                batch["pair_i_rad"], batch["pair_j_rad"],
                batch["pair_i_ang"], batch["pair_j_ang"],
                batch["atom_types"], N, self.c_param_2, self.c_param_3,
                self.n_max_radial, self.n_max_angular, self.l_max_3b,
                self.has_q_222, self.has_q_1111, self.has_q_112,
                self.num_lm, self._c3b, self._c4b, self._c5b, self._c4b2,
                dtype, device,
                return_intermediates=bool(need_forces),
                pair_fn=_grouped_pair if use_grouped_pairs else None,
                derivative_bases=(batch["fkp_rad"].detach(), batch["fkp_ang"].detach()) if use_derivative_cache else None,
                backend=backend,
                has_q_123=self.has_q_123, has_q_233=self.has_q_233,
                has_q_134=self.has_q_134,
            )
            if use_derivative_cache:
                descriptors, s, gn_ang, gnp_rad, gnp_ang = out
            elif need_forces:
                descriptors, s, gn_ang = out
            else:
                descriptors, s, gn_ang = out, None, None
            Ei, qi, qp, Fp, w1_e, w1_q = self._nep_short_range(
                batch, descriptors, need_forces)

        # ---------------- electrostatics (differentiable) ----------------
        pos_w = batch["positions"]
        struct_idx = batch["struct_idx"]
        num_structures = batch["num_structures"]
        if not self.charge_mode:
            Fp_eff = Fp
            E_elec = Ei.new_zeros(num_structures)
        else:
            # GPUMD projects the charges, then its derivatives. The
            # second projection is also required for validation and MD.
            q_sum = qi.new_zeros(num_structures).index_add(0, struct_idx, qi)
            q_cnt = batch["natoms"].to(dtype)
            shift = ((batch["charge"] - q_sum) / q_cnt)[struct_idx]
            q_elec = qi + shift
            electro = self.ewald(
                pos_w, q_elec, ktab, ktab_off, batch_kidx, batch_koff,
                struct_idx, num_structures, batch["struct_offsets"],
                batch["natoms"], analytic_grads=need_forces, layout=batch.get("_ewald_layout"))
            E_elec, W_elec = electro[:2]
            if need_forces:
                D_real, F_elec = electro[2:]
                mean = D_real.new_zeros(num_structures).index_add(0, struct_idx, D_real) / q_cnt
                Fp_eff = Fp + qp * (D_real - mean[struct_idx]).unsqueeze(-1)

        # ---------------- short-range + ZBL terms ----------------
        Ei_total = Ei if relative_energy else Ei - self.b1
        if self.zbl is not None:
            e_zbl, g_zbl = ops.compute_zbl_pair(
                batch["atom_types"], batch["pair_i_ang"], batch["pair_j_ang"],
                batch["rij_ang"], self.zbl_zizj_pair, self.zbl_a_inv_pair,
                self.zbl_rc_inner_pair, self.zbl_rc_outer_pair,
                need_grad=need_forces,
                phi_tab=(self.zbl_phi_pair if self.zbl_flexible is not None
                         else None))
            Ei_total = torch.zeros(
                N, dtype=dtype, device=device).scatter_add_(
                    0, batch["pair_i_ang"], e_zbl).add_(Ei_total)
        else:
            g_zbl = None
        forces = None
        virial = None
        if need_forces:
            forces, virial = ops.compute_analytical_forces(
                Fp_eff, batch["atom_types"], N,
                self.c_param_2, self.c_param_3,
                batch["fkp_rad"], batch["fkp_ang"], batch["blm"],
                batch["pair_i_rad"], batch["pair_j_rad"],
                batch["rij_rad"], batch["d12inv_rad"],
                batch["pair_i_ang"], batch["pair_j_ang"],
                batch["rij_ang"], batch["d12inv_ang"],
                s, gn_ang,
                self.n_max_radial, self.n_max_angular, self.l_max_3b,
                self.has_q_222, self.has_q_1111, self.has_q_112,
                self.num_lm, self._c3b, self._c4b, self._c5b, self._c4b2,
                dtype, device,
                compute_virial=need_virial,
                backend=backend,
                has_q_123=self.has_q_123, has_q_233=self.has_q_233,
                has_q_134=self.has_q_134,
                g_extra_ang=g_zbl,
                gnp_rad_cached=gnp_rad, gnp_ang_cached=gnp_ang,
            )

        if self.charge_mode and forces is not None:
            forces = forces + F_elec
        if self.charge_mode and virial is not None:
            # ``out["virial"]`` is PER ATOM (it is summed over the structure by
            # the trainer / predictor), while the Ewald block returns one
            # tensor per STRUCTURE.  Share it equally over the structure's
            # atoms -- exactly what GPUMD does in
            # find_force_charge_long_range (``g_virial[n] += K_C * sum / Na``).
            # Adding the whole structure virial to every atom multiplied the
            # electrostatic stress by the atom count (248x on the test frame),
            # which is what made the shear components unusable.
            n_at = batch["natoms"].to(dtype)[struct_idx].unsqueeze(-1)
            virial = virial + W_elec[struct_idx] / n_at

        fixed = batch.get("_physics_fixed_natoms")
        if fixed and dtype == torch.float32 and device.type == "cuda":
            Etot = Ei_total.view(num_structures, fixed).sum(1)
        else:
            Etot = torch.zeros(num_structures, dtype=dtype, device=device)
            Etot.scatter_add_(0, struct_idx, Ei_total)
        reference = None if relative_energy else self.forward_reference
        if reference is not None:
            e_ref = reference[batch["atom_types"]]
            if fixed and dtype == torch.float32 and device.type == "cuda":
                Etot = Etot + e_ref.view(num_structures, fixed).sum(1)
            elif getattr(self, "physics_fp32", False):
                Etot = Etot + e_ref.new_zeros(num_structures).scatter_add_(0, struct_idx, e_ref)
            else:
                ref_sum = e_ref.new_zeros(num_structures, dtype=torch.float64)
                Etot = Etot + ref_sum.scatter_add_(0, struct_idx, e_ref.double()).to(dtype)
        Etot = Etot + E_elec

        return {"Ei": Ei_total, "Etot": Etot, "q": qi, "E_elec": E_elec,
                "forces": forces, "virial": virial, "descriptors": descriptors}

    # ------------------------------------------------------------------
    # Descriptor index ordering
    # ------------------------------------------------------------------
    def descriptor_perm_gpumd(self) -> np.ndarray:
        """Index map ``mine[i] -> GPUMD[j]`` for the angular descriptor block.

        The two implementations store the angular components in opposite
        orders.  Inside TorchNEP a component sits at
        ``n_max_radial + 1 + l*(n_max_angular+1) + n``  (all ``n`` of one ``l``
        together), while GPUMD's ``find_q`` / ``q_scaler`` use
        ``n_max_radial + 1 + n*num_L + l``  (all angular momenta of one ``n``
        together).  Verified against GPUMD 5.9.1 with ``output_descriptor 2``
        and by round-tripping its own qnep2 example.  The radial components
        come first and are identical in both.

        Returns an array ``perm`` of length ``dim`` such that
        ``gpumd_vector = mine_vector[perm]``.
        """
        nr = self.n_max_radial + 1
        n_ap1 = self.n_max_angular + 1
        num_l = (self.dim - nr) // n_ap1      # L_max + optional invariants
        perm = np.arange(self.dim)
        for l in range(num_l):
            for n in range(n_ap1):
                perm[nr + n * num_l + l] = nr + l * n_ap1 + n
        return perm

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def save_qnep_txt(self, path: str, max_NN_radial: int,
                      max_NN_angular: int) -> None:
        """Write a GPUMD ``format_version 1`` qNEP model file (``nep.txt``).

        Layout verified against GPUMD's ``write_nep_header`` +
        ``bind_parameters`` (``src/main_nep/nep_charge/nep_charge.cu``)::

            per type t:  w0 (neurons, dim)  b0 (neurons)  w1 (heads, neurons)
            globals   :  [sqrt_epsilon_inf for qNEP only]   b1
            descriptor:  c2 then c3, as (T, T, n+1, basis+1)
            @ parameters N   /  @ q_scaler dim
        """
        if max_NN_radial <= 0 or max_NN_angular <= 0:
            raise ValueError("save_qnep_txt needs positive max_NN_* values "
                             "(use torchnep.train.compute_max_neighbors)")

        def _fmt(v: float) -> str:
            return str(int(v)) if float(v) == int(v) else str(v)

        lines: List[str] = []
        lines.append(f"nep {self.num_types} " + " ".join(self.type_names))
        lines.append("format_version 1")
        lines.append(f"model {self.model_name}")
        pairs = ([(self.rc_radial, self.rc_angular)] if self.rc_radial_per_type is None
                 else zip(self.rc_radial_per_type, self.rc_angular_per_type))
        radii = " ".join(f"{_fmt(r)} {_fmt(a)}" for r, a in pairs)
        lines.append(f"cutoff {radii} {max_NN_radial} {max_NN_angular}")
        lines.append(f"n_max {self.n_max_radial} {self.n_max_angular}")
        lines.append(f"basis_size {self.basis_size_radial} "
                     f"{self.basis_size_angular}")
        flags = [self.l_max_3b, 2 if self.has_q_222 else 0, self.has_q_1111,
                 self.has_q_112, self.has_q_123, self.has_q_233, self.has_q_134]
        while len(flags) > 3 and flags[-1] == 0:
            flags.pop()
        lines.append("l_max " + " ".join(str(x) for x in flags))
        lines.append(f"ann {self.num_neurons} 0")
        lines.append("energy_reference " + " ".join(
            f"{v:.17g}" for v in self.energy_reference.detach().cpu().tolist()))
        if self.zbl is not None:
            tw = self.zbl_typewise_factor
            if self.zbl_flexible is not None:
                lines.append("zbl 0 0")
            elif tw is not None:
                lines.append(f"zbl {self.zbl / 2.0:.9g} {self.zbl:.9g} {tw:.9g}")
            else:
                lines.append(f"zbl {self.zbl / 2.0:.9g} {self.zbl:.9g}")

        params: List[np.ndarray] = []
        for net in self.fitting_nets:
            params.append(net.w0.detach().cpu().numpy().T.reshape(-1))
            params.append(net.b0.detach().cpu().numpy().reshape(-1))
            params.append(net.w1.detach().cpu().numpy().reshape(-1))
        if self.charge_mode:
            params.append(self.sqrt_epsilon_inf.detach().cpu().numpy().reshape(1))
        params.append(self.b1.detach().cpu().numpy().reshape(1))
        # GPUMD's get_c_index order is (t1, t2, n, k), and torch's ops'
        # contraction reads c_param as (T, T, n_max+1, basis+1) as well
        # (its docstring says otherwise, but _scatter_contraction_loop
        # applies c[t1,t2].T to a (pair, k) basis), so no transpose here.
        params.append(self.c_param_2.detach().cpu().numpy().reshape(-1))
        if self.c_param_3 is not None:
            params.append(self.c_param_3.detach().cpu().numpy().reshape(-1))
        flat = np.concatenate(params).astype(np.float64)
        assert flat.size == self.num_qnep_parameters(), (
            f"parameter count {flat.size} != expected "
            f"{self.num_qnep_parameters()}")

        lines.append(f"@ parameters {flat.size}")
        lines.append((" %.9e\n" * flat.size % tuple(flat.tolist())).rstrip("\n"))
        qs = self.q_scaler.detach().cpu().numpy().astype(np.float64)
        # GPUMD writes descriptors as q[l*(n_max_angular+1) + n] and derives
        # q_scaler from that same array, so both are already in TorchNEP's
        # (l, n) order — no permutation.
        lines.append(f"@ q_scaler {qs.size}")
        lines.extend(f" {v:.9e}" for v in qs)
        if self.zbl_flexible is not None:
            zt = self.zbl_flexible.detach().cpu().numpy().reshape(-1)
            lines.append(f"@ zbl_parameters {zt.size}")
            lines.extend(f" {v:.9e}" for v in zt)

        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")

    def save_qnep_legacy(self, path: str, max_NN_radial: int,
                         max_NN_angular: int) -> None:
        """Write the LEGACY ``nep4_charge1/2`` layout that gpumd-wpe accepts.

        gpumd-wpe goes through a vendor library (``wpe.so``) that recognises
        only the older format: the first line is ``nep4_charge2`` (or
        ``_charge1``) instead of ``nep <T> <elements>``, there is no
        ``format_version`` line, every parameter is written one per line with
        no ``@ parameters`` header, and — importantly — **there is no
        ``energy_reference`` field**.  GPUMD's own reader (GPUMD <= 5.9's
        ``force/nep_charge.cu``) binds the same parameter order we already
        use, EXCEPT that it transposes each descriptor segment from the
        basis-major layout this file uses into the type-pair-major one the
        kernels want (``NEP_Model_Input::get_descriptor_parameters_type_pair``).
        The per-element reference therefore has to be folded into the single
        global bias ``b1`` for the model to mean the same thing:

            E = sum_i F_i + sum_i ref[t_i] - b1
              = sum_i (F_i + ref[t_i]) - b1

        A single ``b1`` cannot absorb a *per-element* offset exactly, so this
        conversion is only exact when all elements share the reference (which
        is the case when ``energy_reference`` was fitted on a single
        composition) or when the reference is zero.  The per-frame error is
        printed so the size of the approximation is known: it equals the
        spread of ``sum_i ref[t_i]`` across the training set, divided by N.
        """
        if self.charge_mode not in (1, 2):
            raise ValueError(
                f"legacy (wpe) export supports qnep1/qnep2 only, "
                f"not {self.model_name}")
        ref = self.energy_reference.detach().cpu().numpy()
        ref_spread = float(ref.max() - ref.min())
        bias = float(self.b1.detach().cpu()) + float(ref.mean())

        lines: List[str] = []
        tag = "nep4_charge2" if self.charge_mode == 2 else "nep4_charge1"
        if self.zbl is not None:
            tag = tag.replace("nep4_", "nep4_zbl_")
        lines.append(f"{tag} {self.num_types} " + " ".join(self.type_names))
        if self.zbl is not None:
            tw = self.zbl_typewise_factor
            if tw is not None:
                lines.append(f"zbl {self.zbl / 2.0:.9g} {self.zbl:.9g} {tw:.9g}")
            else:
                lines.append(f"zbl {self.zbl / 2.0:.9g} {self.zbl:.9g}")
        lines.append(f"cutoff {self.rc_radial:g} {self.rc_angular:g} "
                     f"{max_NN_radial} {max_NN_angular}")
        lines.append(f"n_max {self.n_max_radial} {self.n_max_angular}")
        lines.append(f"basis_size {self.basis_size_radial} "
                     f"{self.basis_size_angular}")
        flags = [self.l_max_3b, 2 if self.has_q_222 else 0, self.has_q_1111,
                 self.has_q_112, self.has_q_123, self.has_q_233, self.has_q_134]
        lines.append("l_max " + " ".join(str(x) for x in flags))
        lines.append(f"ANN {self.num_neurons} 0")

        vals: List[float] = []
        for net in self.fitting_nets:
            vals.extend(net.w0.detach().cpu().numpy().T.reshape(-1).tolist())
            vals.extend(net.b0.detach().cpu().numpy().reshape(-1).tolist())
            vals.extend(net.w1.detach().cpu().numpy().reshape(-1).tolist())
        vals.append(float(self.sqrt_epsilon_inf.detach().cpu()))
        vals.append(bias)
        # Descriptor coefficients: the legacy file flattens ``c`` basis-major
        # (``index = k * T^2 + t_center * T + t_neighbor``) while both NEPModel
        # and the new format use C order over ``[t_c, t_n, n, k]``.  So each
        # segment is the TRANSPOSE of the (T^2, basis) view — not a copy.
        T2 = self.num_types ** 2
        for c in (self.c_param_2, self.c_param_3):
            if c is not None:
                arr = c.detach().cpu().numpy().reshape(T2, -1)
                vals.extend(arr.T.reshape(-1).tolist())
        lines.append((" %.10e\n" * len(vals) % tuple(vals)).rstrip("\n"))
        lines.extend(f" {v:.10e}"
                     for v in self.q_scaler.detach().cpu().numpy())

        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        # The reference is folded into b1: report how much of it cannot be
        # represented (a per-element spread shows up as a per-frame error).
        print(f"  legacy export: energy_reference folded into b1 "
              f"(mean {ref.mean():+.4f} eV/atom, spread {ref_spread:.4f})")


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
def _read_blocks(path: str) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """Split a ``format_version 1`` model file into header fields and blocks."""
    fields: List[str] = []
    blocks: Dict[str, List[float]] = {}
    sizes = {}
    current = None
    with open(path) as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("@"):
                parts = line[1:].split()
                if len(parts) != 2 or parts[0] in blocks:
                    raise ValueError(f"{path}: invalid or duplicate block {line}")
                current = parts[0]
                sizes[current] = int(parts[1])
                blocks[current] = []
            elif current is not None:
                blocks[current].extend(map(float, line.split()))
            else:
                fields.append(line)
    if not fields or not fields[0].startswith("nep ") or "format_version 1" not in fields:
        raise ValueError(f"{path}: expected a GPUMD format_version 1 model")
    if not {"parameters", "q_scaler"}.issubset(blocks):
        raise ValueError(f"{path}: missing parameters or q_scaler block")
    for name, count in sizes.items():
        if len(blocks[name]) != count:
            raise ValueError(f"{path}: expected {count} entries in {name}")
    return fields, {k: np.asarray(v, dtype=np.float64) for k, v in blocks.items()}


def load_qnep_txt(path: str, config: Optional[dict] = None, *, dtype=None) -> QNEPModel:
    """Load a nep/qnep2/qnep3 ``nep.txt`` written by GPUMD or :meth:`save_qnep_txt`.

    ``config`` may be given to override architecture hyper-parameters; by
    default everything is read from the file header.
    """
    with open(path) as f:
        head = f.readline().split()
    if head and head[0] == "nep4":
        with open(path) as f:
            f.readline()
            rows = [f.readline().split() for _ in range(5)]
            if ([r[0] if r else "" for r in rows] !=
                    ["cutoff", "n_max", "basis_size", "l_max", "ANN"] or
                    len(rows[0]) != 5 or len(rows[1]) != 3 or len(rows[2]) != 3 or
                    not 3 <= len(rows[3]) <= 8 or len(rows[4]) != 3 or rows[4][2] != "0"):
                raise ValueError(f"{path}: unsupported legacy NEP layout")
            count = 0
            for line in f:
                if not line.strip():
                    continue
                try:
                    value = float(line)
                except ValueError:
                    raise ValueError(f"{path}: invalid legacy parameter") from None
                if not np.isfinite(value):
                    raise ValueError(f"{path}: non-finite legacy parameter")
                count += 1
        cfg = {"charge_mode": 0, "num_types": int(head[1]), "type_names": head[2:]}
        if len(cfg["type_names"]) != cfg["num_types"]:
            raise ValueError(f"{path}: invalid element list")
        for parts in rows:
            key = parts[0]
            if key == "cutoff":
                cfg["cutoff_radial"], cfg["cutoff_angular"] = map(float, parts[1:3])
            elif key in ("n_max", "basis_size"):
                cfg[key + "_radial"], cfg[key + "_angular"] = map(int, parts[1:3])
            elif key == "l_max":
                cfg[key] = list(map(int, parts[1:]))
                if len(cfg[key]) == 2:
                    if cfg[key][1] not in (0, 1, 2):
                        raise ValueError(f"{path}: invalid legacy l_max")
                    cfg[key] = [cfg[key][0], 2 if cfg[key][1] else 0, 0]
            elif key == "ANN":
                cfg["neuron"] = int(parts[1])
        if config:
            cfg.update(config)
        from .parse import _check_gpumd_layout
        _check_gpumd_layout(cfg)
        if any(int(x) <= 0 for x in rows[0][3:]):
            raise ValueError(f"{path}: invalid neighbor limits")
        model = QNEPModel(cfg)
        if dtype is not None:
            model.to(dtype=dtype)
        if count != model.num_qnep_parameters() + model.dim:
            raise ValueError(f"{path}: incorrect legacy parameter count")
        model.load_weights_from_nep_txt(path)
        model.config = dict(cfg)
        return model
    if head and head[0].startswith("nep4"):
        raise ValueError(f"{path}: unsupported legacy model layout {head[0]}")
    fields, blocks = _read_blocks(path)
    cfg: Dict = {}
    for line in fields:
        parts = line.split()
        key = parts[0].lower()
        if key == "nep":
            cfg["num_types"] = int(parts[1])
            cfg["type_names"] = parts[2:2 + int(parts[1])]
        elif key == "model":
            name = parts[1].lower()
            cfg["charge_mode"] = {"nep": 0, "qnep2": 2, "qnep3": 3}.get(name)
            if cfg["charge_mode"] is None:
                raise ValueError(f"{path}: model '{parts[1]}' is not nep/qnep2/qnep3")
        elif key == "cutoff":
            vals = [float(x) for x in parts[1:]]
            if len(vals) not in (4, 2 * cfg["num_types"] + 2):
                raise ValueError(f"{path}: invalid cutoff field")
            radial, angular = vals[:-2:2], vals[1:-2:2]
            cfg["cutoff_radial"], cfg["cutoff_angular"] = max(radial), max(angular)
            cfg["cutoff_radial_per_type"] = radial if len(radial) > 1 else None
            cfg["cutoff_angular_per_type"] = angular if len(angular) > 1 else None
        elif key == "n_max":
            cfg["n_max_radial"], cfg["n_max_angular"] = int(parts[1]), int(parts[2])
        elif key == "basis_size":
            cfg["basis_size_radial"], cfg["basis_size_angular"] = int(parts[1]), int(parts[2])
        elif key == "l_max":
            cfg["l_max"] = [int(x) for x in parts[1:]]
        elif key == "ann":
            cfg["neuron"] = int(parts[1])
        elif key == "zbl":
            rc_inner, rc_outer = float(parts[1]), float(parts[2])
            if (rc_inner, rc_outer) == (0.0, 0.0):
                cfg["_zbl_flexible"] = True
            else:
                # Config keys must be the ones NEPModel actually reads:
                # ``zbl`` is the OUTER cutoff (NEPModel halves it again), and
                # the typewise factor has its own key.
                cfg["zbl"] = rc_outer
                if len(parts) > 3:
                    cfg["typewise_cutoff_zbl_factor"] = float(parts[3])
    if "charge_mode" not in cfg:
        raise ValueError(f"{path}: missing model field")
    if cfg.pop("_zbl_flexible", False):
        table = blocks["zbl_parameters"].reshape(-1, 10)
        cfg["zbl_flexible"] = table.tolist()
        cfg["zbl"] = float(table[:, 1].max())
    if config:
        cfg.update(config)
    cfg.setdefault("neuron", 30)
    cfg.setdefault("l_max", [4, 1, 0])
    model = QNEPModel(cfg)
    if dtype is not None:
        model.to(dtype=dtype)
    # Keep the full config so callers can rebuild neighbour lists / data
    # stores for this model without re-deriving anything.
    model.config = dict(cfg)

    t = model.num_types
    n = model.num_neurons
    d = model.dim
    p = blocks["parameters"]
    if len(p) != model.num_qnep_parameters() or len(blocks["q_scaler"]) != d:
        raise ValueError(f"{path}: incorrect parameter or q_scaler count for {model.model_name}")
    idx = 0

    def take(k):
        nonlocal idx
        v = p[idx:idx + k]
        idx += k
        return torch.from_numpy(np.ascontiguousarray(v))

    for net in model.fitting_nets:
        # file is (neurons, dim) in GPUMD's descriptor order -> ours
        net.w0.data.copy_(take(n * d).reshape(n, d).T)
        net.b0.data.copy_(take(n))
        net.w1.data.copy_(take(net.w1.numel()).reshape_as(net.w1))
    if model.charge_mode:
        model.sqrt_epsilon_inf.data.copy_(take(1)[0])
    model.b1.data.copy_(take(1)[0])
    # Descriptor coefficients: GPUMD stores them as
    #   c[((t1*T + t2)*(n_max+1) + n)*(basis+1) + k]
    # (get_c_index: type pair outer, then n, then basis k), i.e. shape
    # (T, T, n_max+1, basis+1), matching TorchNEP.
    n2 = (model.n_max_radial + 1) * (model.basis_size_radial + 1)
    model.c_param_2.data.copy_(
        take(n2 * t * t).reshape(t, t, model.n_max_radial + 1,
                                 model.basis_size_radial + 1))
    if model.c_param_3 is not None:
        n3 = (model.n_max_angular + 1) * (model.basis_size_angular + 1)
        model.c_param_3.data.copy_(
            take(n3 * t * t).reshape(t, t, model.n_max_angular + 1,
                                     model.basis_size_angular + 1))
    qs = np.ascontiguousarray(blocks["q_scaler"])
    model.q_scaler.copy_(torch.from_numpy(qs))

    for line in fields:
        parts = line.split()
        if parts[0].lower() == "energy_reference":
            model.energy_reference.copy_(
                torch.tensor([float(x) for x in parts[1:1 + t]], dtype=model.energy_reference.dtype))
    return model
