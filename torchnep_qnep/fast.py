"""Fixed-geometry CUDA training for compact NEP and qNEP batches.

The cache holds only functions of the input structures and fixed constants.
The descriptor coefficients, ANN outputs and optional charge response are
differentiated afresh on each step. No state is added to model checkpoints.
"""

from __future__ import annotations

import numpy as np
from .pipeline import PackedStep
import torch
from torchnep import ops

from .model import K_C_SP


def _center_path(model):
    # A warp can keep all the harmonic components and their directional
    # derivatives in one shared tile for common low-order descriptors.
    return model.num_lm <= 32 and model.n_max_angular < 8


def _counts(index, size):
    # bincount reads the largest index back to the CPU even with minlength.
    bins = index.new_zeros(size, dtype=torch.int32)
    return bins.scatter_add_(0, index.long(), bins.new_ones(index.shape))


def _angular_tiles(sizes, capacity):
    # Invert the per-type prefix sums on device, including empty type pairs.
    blocks = (sizes.long() + 127) // 128
    ends = blocks.cumsum(1)
    slots = torch.arange(capacity, device=sizes.device).expand(len(sizes), -1).contiguous()
    group = torch.searchsorted(ends, slots, right=True)
    valid = group < sizes.size(1)
    group.clamp_max_(sizes.size(1) - 1)
    size = sizes.gather(1, group)
    offset = (slots - (ends - blocks).gather(1, group)) * 128
    start = (sizes.cumsum(1) - sizes).gather(1, group) + offset
    return torch.stack((start * valid, (size - offset).clamp_max(128) * valid), -1).int()


class _EdgeIndex:
    """Map each atom to both ends of all its incident directed pairs."""

    def __init__(self, pairs, n, atoms):
        self.rows = pairs.starts.new_zeros(n, atoms + 1)
        self.index = pairs.starts.new_empty(2 * pairs.stride)

    def fill(self, pairs, frame, start, end):
        # Both sorted pair tables preserve frame order. Nonnegative indices
        # are outgoing edges, bitwise complements are incoming edges.
        # This also handles periodic self images and repeated neighbours.
        atoms = self.rows.shape[1] - 1
        lo, hi = pairs.offset[start], pairs.offset[end]
        if hi == lo:
            return
        key = (pairs.pair[:2, lo:hi] + frame.int() * atoms).flatten()
        local = torch.arange(hi - lo, device=key.device, dtype=torch.int32)
        local -= pairs.starts[frame + start] - lo
        self.index[2 * lo : 2 * hi] = torch.cat((local, ~local))[key.argsort(stable=True)]
        counts = _counts(key, (end - start) * atoms)
        self.rows[start:end, 1:] = counts.view(end - start, atoms).cumsum(1)


class _RadialGeometry:
    def __init__(self, cache, store):
        self.a = cache.atoms
        m = cache.model
        self.nt = m.num_types
        self.nr, self.kr = m.n_max_radial + 1, m.basis_size_radial + 1
        self.capacity = max(1, int(store._nrad.max()))
        self.offset = np.r_[0, store._nrad.cumsum()]
        self.stride = int(self.offset[-1])
        dev = cache.device
        self.starts = torch.from_numpy(self.offset.astype(np.int32)).to(dev, non_blocking=True)
        self.pair = torch.empty(3, self.stride, device=dev, dtype=torch.int32)
        self.edges = _EdgeIndex(self, store.n, cache.atoms) if _center_path(cache.model) else None
        self.geo = torch.empty(self.kr + 3, self.stride, device=dev, dtype=torch.float32)
        self.rows = self.pair.new_zeros(store.n, self.a * self.nt + 1)
        self.deriv = self.geo.new_empty(self.stride, self.kr)
        self.basis = self.geo.new_zeros(store.n, self.a, self.nt, self.kr)

    def fill(self, batch, start, end, atom_base):
        i, j = batch["pair_i_rad"], batch["pair_j_rad"]
        t = batch["atom_types"][j]
        frame = batch["struct_idx"][i]
        base = atom_base[frame]
        rows = slice(self.offset[start], self.offset[end])
        group = (frame * self.a + i - base) * self.nt + t
        perm = group.argsort(stable=True)
        self.pair[:, rows] = torch.stack((i - base, j - base, t))[:, perm]
        if self.edges is not None:
            self.edges.fill(self, batch["struct_idx"][i][perm], start, end)
        deriv = (batch["fkp_rad"] * batch["d12inv_rad"][:, None])[perm]
        self.deriv[rows] = deriv
        self.geo[:, rows] = torch.cat((batch["rij_rad"][perm], deriv), 1).T
        size = _counts(group, (end - start) * self.a * self.nt)
        self.rows[start:end, 1:] = size.view(end - start, -1).cumsum(1)
        self.basis[start:end].view(-1, self.kr).index_add_(0, group, batch["fk_rad"])

    def contract(self, ids, c, x, dynamic):
        out = c.new_empty(len(ids) * self.a, self.nr)
        self.run("radial", self.a * 16, len(ids), ids, self.loc, c, x, out, dynamic, self.nr)
        return out

    def gradient(self, ids, c, x, y, dynamic):
        dc = torch.zeros_like(c)
        self.run(
            "radial_dc",
            128 * self.nt * self.nt,
            len(ids),
            ids,
            self.members,
            self.offsets,
            x,
            y.contiguous(),
            dc,
            dynamic,
            self.nr,
        )
        return dc

    def pair_op(self, ids, wc, f, v, db, *, per_edge=False):
        self.run(
            "radial_pairs",
            self.capacity,
            len(ids),
            ids,
            self.starts,
            self.pair,
            self.geo,
            self.stride,
            wc,
            f,
            v,
            db,
            self.capacity,
            int(per_edge),
        )


class _Radial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, ids, r):
        ctx.save_for_backward(c, ids)
        ctx.rad = r
        return r.contract(ids, c, r.basis, 0)

    @staticmethod
    def backward(ctx, grad):
        c, ids = ctx.saved_tensors
        r = ctx.rad
        return r.gradient(ids, c, r.basis, grad, 0), None, None


class _RadialForces(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, w, ids, r, virial):
        w = w.contiguous()
        wc = w.new_empty(len(w), r.nt * r.kr)
        f = w.new_zeros(len(w), 3)
        v = w.new_zeros(len(ids), 9) if virial else None
        r.run("radial_weights", wc.numel() // len(ids), len(ids), ids, r.loc, c, w, wc, r.nr)
        r.pair_op(ids, wc, f, v, None)
        ctx.save_for_backward(c, w, ids)
        ctx.rad = r
        return f, v

    @staticmethod
    def backward(ctx, df, dv):
        c, w, ids = ctx.saved_tensors
        r = ctx.rad
        db = w.new_empty(len(w), r.nt * r.kr)
        direction = w.new_empty(len(ids), r.capacity)
        r.pair_op(ids, None, df.contiguous(), None if dv is None else dv.contiguous(), direction)
        r.run(
            "radial_direction",
            r.a * r.nt * 16,
            len(ids),
            ids,
            r.starts,
            r.rows,
            r.deriv,
            direction,
            db,
            r.capacity,
        )
        return r.gradient(ids, c, db, w, 1), r.contract(ids, c, db, 1), None, None, None


class _AngularGeometry:
    def __init__(self, cache, store, channels, width, lm):
        self.atoms = cache.atoms
        self.num_types = cache.model.num_types
        self.channels, self.lm = channels, lm
        counts = store._nang
        self.capacity = max(1, int(counts.max()))
        self.offset = np.r_[0, counts.cumsum()]
        self.stride = int(self.offset[-1])
        dev = store.device
        self.starts = torch.from_numpy(self.offset.astype(np.int32)).to(dev, non_blocking=True)
        self.harmonics = None
        self.rows = torch.zeros(store.n, cache.atoms + 1, device=dev, dtype=torch.int32)
        self.order = torch.empty(self.stride, dtype=torch.int32, device=dev)
        tile_count = self.capacity // 128 + cache.model.num_types**2
        self.tiles = torch.zeros(store.n, tile_count, 2, dtype=torch.int32, device=dev)
        self.pair = torch.empty(3, self.stride, device=dev, dtype=torch.int32)
        self.edges = _EdgeIndex(self, store.n, cache.atoms) if _center_path(cache.model) else None
        columns = 2 * width + 4 + (lm if lm > 32 else 0)
        self.geo = torch.empty(columns, self.stride, device=dev, dtype=torch.float32)
        self.xyz = self.geo[2 * width :]
        if lm > 32:
            self.harmonics = self.geo.new_empty(self.stride, lm)

    def fill(self, batch, start, end, atom_base):
        def get(name):
            return batch[name + "_ang"]

        i, j = get("pair_i"), get("pair_j")
        types = batch["atom_types"]
        t = types[i] * self.num_types + types[j]
        base = atom_base[batch["struct_idx"][i]]
        rows = slice(self.offset[start], self.offset[end])
        # Pack each type pair into blocks of at most 128 neighbors. Each
        # block reduces its coefficient gradients in shared memory.
        types2 = self.num_types**2
        group = batch["struct_idx"][i] * types2 + t
        perm = group.argsort(stable=True)
        sizes = _counts(group, (end - start) * types2).view(end - start, -1)
        self.tiles[start:end] = _angular_tiles(sizes, self.tiles.size(1))
        self.pair[:, rows] = torch.stack((i - base, j - base, t))[:, perm]
        if self.edges is not None:
            self.edges.fill(self, batch["struct_idx"][i][perm], start, end)
        rij, inv = get("rij"), get("d12inv")
        cols = [get("fk"), get("fkp"), rij, inv[:, None]]
        if self.lm > 32:
            cols.append(batch["blm"])
        slot = batch["struct_idx"][i] * self.atoms + i - base
        count = _counts(slot, (end - start) * self.atoms)
        self.rows[start:end, 1:] = count.view(end - start, -1).cumsum(1)
        # sum_ang walks neighbors in center order. Map each neighbor
        # back to the type-sorted pair table and cache both harmonic
        # layouts only when the expansion is too large for registers.
        by_atom = i.argsort(stable=True)
        if self.harmonics is not None:
            self.harmonics[rows] = batch["blm"][by_atom]
        frame_start = self.starts[batch["struct_idx"][i] + start] - self.offset[start]
        self.order[rows] = perm.argsort()[by_atom] - frame_start[by_atom]
        self.geo[:, rows] = torch.cat(cols, 1)[perm].T

    def aggregate(self, ids, g, direction, result):
        self.run(
            "sum_ang",
            self.atoms * self.run.sum_threads,
            len(ids),
            ids,
            self.starts,
            self.rows,
            self.order,
            self.xyz if self.harmonics is None else self.harmonics,
            g,
            direction,
            result,
            self.capacity,
            self.stride,
        )

    def launch(self, name, ids, *args, compact=False):
        self.run(
            name + "_ang",
            self.capacity,
            len(ids),
            ids,
            self.starts,
            self.pair,
            self.geo,
            *args,
            self.stride,
            self.capacity,
            *((int(compact),) if name != "moment" else ()),
        )


class _Moments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, ids, pairs):
        n = pairs.channels
        s = c.new_empty(len(ids) * pairs.atoms, pairs.lm, n)
        g = c.new_empty(len(ids), 2 * n, pairs.capacity)
        pairs.launch("moment", ids, c.contiguous(), g)
        pairs.aggregate(ids, g, None, s)
        ctx.save_for_backward(ids)
        ctx.pairs, ctx.shape = pairs, c.shape
        return s, g

    @staticmethod
    def backward(ctx, ds, dg):
        (ids,) = ctx.saved_tensors
        p = ctx.pairs
        dc = ds.new_zeros(ctx.shape)
        ds = ds.contiguous()
        if ds.data_ptr() % 16:
            ds = ds.clone()
        p.run(
            "tiles_ang",
            p.tiles.shape[1] * 128,
            len(ids),
            ids,
            p.starts,
            p.pair,
            p.geo,
            p.tiles,
            ds,
            dg.contiguous(),
            dc,
            p.stride,
            p.capacity,
        )
        return dc, None, None


class _Forces(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, g, ids, pairs, virial):
        f = weight.new_zeros(len(weight), 3)
        v = weight.new_zeros(len(weight), 9) if virial else None
        w = weight.contiguous()
        pairs.launch("force", ids, g, w, f, v)
        ctx.save_for_backward(ids, g, w)
        ctx.pairs = pairs
        return f, v

    @staticmethod
    def backward(ctx, df, dv):
        ids, g, w = ctx.saved_tensors
        dw, dg = torch.empty_like(w), torch.empty_like(g)
        aux = g.new_empty(len(ids), ctx.pairs.capacity, ctx.pairs.lm + 1)
        ctx.pairs.launch(
            "adjoint", ids, g, w, df.contiguous(), None if dv is None else dv.contiguous(), aux, dg
        )
        ctx.pairs.aggregate(ids, g, aux, dw)
        return dw, dg, None, None, None


class _ElectroEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, ids, cache):
        q = q.contiguous()
        potential = torch.empty_like(q)
        cache.electro("electro_energy", ids, q, potential)
        ctx.save_for_backward(potential)
        return (q * potential).sum(1)

    @staticmethod
    def backward(ctx, grad):
        potential, = ctx.saved_tensors
        return 2 * potential * grad[:, None], None, None


class _Electro(torch.autograd.Function):
    """The six virial terms are quadratic forms with symmetric matrices.
    Their derivatives use Wq saved by the forward pass, so backward only
    streams the potential and the three skew-symmetric force matrices.
    """

    @staticmethod
    def forward(ctx, q, ids, cache, virial):
        q = q.contiguous()
        h = q.new_empty(*q.shape, 10)
        cache.electro("electro", ids, q, h, int(virial))
        ctx.cache = cache
        ctx.save_for_backward(ids, h, q)
        v = (q[:, :, None] * h[:, :, 4:]).sum(1) if virial else None
        return h[:, :, 0], q[:, :, None] * h[:, :, 1:4], v

    @staticmethod
    def backward(ctx, dp, df, dv):
        ids, h, q = ctx.saved_tensors
        dq = torch.zeros_like(q)
        ctx.cache.electro(
            "electro_back",
            ids,
            q,
            dq,
            h,
            dp.contiguous(),
            df.contiguous(),
            None if dv is None else dv.contiguous(),
        )
        return dq, None, None, None


def _net_grad(cache, ids, w, x, pd, h, de, dq, db, dout):
    dw = torch.zeros_like(w)
    t, d, n = w.shape
    args = ids, cache.rad.members, cache.rad.offsets
    cache.run(
        "net_outer",
        128 * t * ((d + 31) // 32) * ((n + 31) // 32),
        len(ids),
        *args,
        x,
        pd,
        cache.model.q_scaler,
        dw,
    )
    cache.run("net_reduce", 128 * t * ((n + 31) // 32), len(ids), *args, h, pd, de, dq, db, dout)
    return dw


class _Network(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, heads, ids, cache):
        e = x.new_empty(len(ids), cache.atoms)
        q = torch.empty_like(e)
        h = x.new_empty(len(x), w.size(2))
        cache.run(
            "ann",
            cache.atoms * 32,
            len(ids),
            ids,
            cache.locations,
            x,
            w,
            b,
            heads,
            cache.model.q_scaler,
            h,
            e,
            q,
        )
        ctx.cache = cache
        ctx.save_for_backward(x, w, b, heads, h, ids)
        return e, q, h

    @staticmethod
    def backward(ctx, de, dq, dh):
        x, w, b, heads, h, ids = ctx.saved_tensors
        c = ctx.cache
        dx = torch.empty_like(x)
        db, dout = torch.zeros_like(b), torch.zeros_like(heads)
        v = torch.empty_like(h)
        de, dq = de.contiguous(), dq.contiguous()
        c.run(
            "ann_back",
            c.atoms * 32,
            len(ids),
            ids,
            c.locations,
            x,
            w.mT.contiguous(),
            b,
            heads,
            c.model.q_scaler,
            h,
            de,
            dq,
            dh.contiguous(),
            dx,
            v,
        )
        return dx, _net_grad(c, ids, w, x, v, h, de, dq, db, dout), db, dout, None, None


class _Response(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, pot, w, heads, ids, cache):
        fp = h.new_empty(len(h), w.size(1))
        pot = pot.contiguous()
        cache.run(
            "response_fwd",
            cache.atoms * 32,
            len(ids),
            ids,
            cache.locations,
            h,
            pot,
            w.mT.contiguous(),
            heads,
            cache.model.q_scaler,
            fp,
        )
        ctx.cache = cache
        ctx.save_for_backward(h, pot, w, heads, ids)
        return fp

    @staticmethod
    def backward(ctx, dfp):
        h, pot, w, heads, ids = ctx.saved_tensors
        c = ctx.cache
        dh, dp, dout = torch.empty_like(h), torch.empty_like(pot), torch.zeros_like(heads)
        v, g = torch.empty_like(h), torch.empty_like(h)
        dfp = dfp.contiguous()
        c.run(
            "response_back",
            c.atoms * 32,
            len(ids),
            ids,
            c.locations,
            h,
            pot,
            w,
            heads,
            c.model.q_scaler,
            dfp.contiguous(),
            dh,
            dp,
            g,
            v,
        )
        return dh, dp, _net_grad(c, ids, w, dfp, v, g, None, pot, None, dout), dout, None, None


def _geometry_ranges(store):
    """Bound preprocessing workspace by pair counts, independent of SGD batches."""
    # Collation, sorting and harmonics are much cheaper in contiguous blocks.
    # Limit temporary pair buffers and padded atom/type tables for dense cells.
    radial = np.r_[0, store._nrad.cumsum(dtype=np.int64)]
    angular = np.r_[0, store._nang.cumsum(dtype=np.int64)]
    limit = max(1, min(256, 16384 // int(store._nat.max())))
    start = 0
    while start < store.n:
        end = min(
            start + limit,
            store.n,
            int(radial.searchsorted(radial[start] + 131072, side="right")) - 1,
            int(angular.searchsorted(angular[start] + 65536, side="right")) - 1,
        )
        end = max(start + 1, end)
        yield start, end
        start = end


class Geometry:
    @torch.no_grad()
    def __init__(self, model, store, compilation=None, *, force_only=False):
        from .kernels import Kernels, _groups

        self.model = model
        self.has_virial = store.has_virial
        dev = self.device = store.device
        a = self.atoms = int(store._nat.max())
        self.rad = _RadialGeometry(self, store)
        self.ang = _AngularGeometry(
            self, store, model.n_max_angular + 1, model.basis_size_angular + 1, model.num_lm
        )
        self.nat = store._nat_t.to(dev, torch.int32)
        self.zbl = torch.zeros(store.n, a, device=dev, dtype=torch.float32)
        # ZBL depends only on the geometry. Reduce its pair derivatives once
        # and reuse the per-atom force and per-frame virial in every epoch.
        self.zbl_force = self.zbl_virial = None
        if model.zbl is not None:
            self.zbl_force = self.zbl.new_zeros(store.n, a, 3)
            self.zbl_virial = self.zbl.new_zeros(store.n, 9)
        for start, end in _geometry_ranges(store):
            batch = store.collate(list(range(start, end)))
            base = batch["struct_offsets"]
            self.rad.fill(batch, start, end, base)
            if model.zbl is not None:
                i = batch["pair_i_ang"]
                e, dz = ops.compute_zbl_pair(
                    batch["atom_types"],
                    i,
                    batch["pair_j_ang"],
                    batch["rij_ang"],
                    model.zbl_zizj_pair,
                    model.zbl_a_inv_pair,
                    model.zbl_rc_inner_pair,
                    model.zbl_rc_outer_pair,
                    need_grad=True,
                    phi_tab=model.zbl_phi_pair if model.zbl_flexible is not None else None,
                )
                sid = batch["struct_idx"][i]
                offset = sid * a - base[sid]
                self.zbl[start:end].view(-1).scatter_add_(0, offset + i, e)
                force = self.zbl_force[start:end].view(-1, 3)
                force.index_add_(0, offset + i, dz)
                force.index_add_(0, offset + batch["pair_j_ang"], dz, alpha=-1)

                virial = batch["rij_ang"][:, :, None] * dz[:, None, :]
                self.zbl_virial[start:end].index_add_(0, sid, virial.view(-1, 9), alpha=-1)
            self.ang.fill(batch, start, end, base)

        def padded(t, value=0):
            return torch.nn.utils.rnn.pad_sequence(
                t.split(store.natoms), batch_first=True, padding_value=value
            ).to(dev)

        self.mask = torch.arange(a, device=dev)[None] < self.nat[:, None]
        self.types = padded(store._at_all)
        self.type_ids = self.types.int()
        self.targets = dict(
            energy=store._energy_t.to(dev),
            weight=store._w_t.to(dev),
            virial=store._v_all.to(dev),
            forces=padded(store._f_all),
            charge=torch.tensor(store.charge, device=dev, dtype=store.dtype),
            natoms=self.nat.float(),
        )
        self._species_layout(store.n)
        self.full = torch.tensor([0, 3, 5, 3, 1, 4, 5, 4, 2], device=dev)
        if model.charge_mode:
            self._build_electro(store, force_only)
        # Cache construction uses only PyTorch and can run while NVRTC is busy.
        if compilation is not None:
            compilation.result()
        self.run = self.rad.run = self.ang.run = Kernels(dev, model, a)
        self.angular_threads = ((a * self.ang.channels + 31) // 32) * 32 * len(_groups(model))

    def _species_layout(self, n):
        model, dev, a = self.model, self.device, self.atoms
        # Group rows for each species for the coefficient and network
        # gradients. A negative type marks padding in the forward kernels.
        self.locations = self.type_ids.masked_fill(~self.mask, -1)
        self.rad.loc = self.locations
        self.rad.members = self.locations.masked_fill(~self.mask, model.num_types).argsort(1).int()
        self.rad.offsets = torch.zeros(n, model.num_types + 1, dtype=torch.int32, device=dev)
        self.rad.offsets[:, 1:] = torch.stack(
            [(self.locations == i).sum(1) for i in range(model.num_types)], 1
        ).cumsum(1)
        # Pad only the tile index, never the atoms within a species.
        self.rad.tiles = self.rad.offsets.new_zeros(n, a // 16 + model.num_types, 3)
        atoms = self.rad.offsets[:, 1:] - self.rad.offsets[:, :-1]
        tiles = (atoms + 15) // 16
        slot, typ = torch.where(tiles)
        count = tiles[slot, typ]
        rank = torch.arange(count.sum(), device=dev) - torch.repeat_interleave(
            count.cumsum(0) - count, count
        )
        index = torch.repeat_interleave((tiles.cumsum(1) - tiles)[slot, typ], count) + rank
        slot, typ = torch.repeat_interleave(slot, count), torch.repeat_interleave(typ, count)
        self.rad.tiles[slot, index] = torch.stack(
            (
                self.rad.offsets[slot, typ] + rank * 16,
                (atoms[slot, typ] - rank * 16).clamp_max(16),
                typ,
            ),
            1,
        ).int()

    @torch.no_grad()
    def for_batch(self, store, indices, batch):
        from types import SimpleNamespace

        n, a = len(indices), self.atoms
        if (not n or self.model.charge_mode or self.model.zbl is not None
                or any(store.natoms[i] != a for i in indices)):
            return None
        subset = SimpleNamespace(n=n, _nrad=store._nrad[indices],
                                 _nang=store._nang[indices], device=self.device)
        if (int(subset._nrad.sum()) >= 2**31 or int(subset._nang.sum()) >= 2**31
                or n > 65535):
            return None
        result = object.__new__(Geometry)
        result.model, result.device, result.atoms = self.model, self.device, a
        result.run = self.run
        result.rad = _RadialGeometry(result, subset)
        result.ang = _AngularGeometry(result, subset, self.model.n_max_angular + 1,
                                      self.model.basis_size_angular + 1, self.model.num_lm)
        result.rad.run = result.ang.run = self.run
        result.rad.fill(batch, 0, n, batch["struct_offsets"])
        result.ang.fill(batch, 0, n, batch["struct_offsets"])
        result.types = batch["atom_types"].view(n, a)
        result.type_ids = result.types.int()
        result.mask = torch.ones((n, a), dtype=torch.bool, device=self.device)
        result.nat = torch.full((n,), a, dtype=torch.int32, device=self.device)
        result.targets = {"natoms": result.nat.float()}
        result.zbl = torch.zeros((n, a), dtype=torch.float32, device=self.device)
        result.zbl_force = result.zbl_virial = None
        index = torch.as_tensor(indices, dtype=torch.long).to(self.device, non_blocking=True)
        result.locations = self.locations.index_select(0, index)
        result.rad.loc = result.locations
        for name in ("members", "offsets", "tiles"):
            setattr(result.rad, name, getattr(self.rad, name).index_select(0, index))
        result.angular_threads = self.angular_threads
        result.full = self.full
        return result

    def _build_electro(self, store, force_only):
        # C_ij = K sum_k G cos(phase_i - phase_j). B has the corresponding
        # sine and 2*k factor. W multiplies C's summand by I - akf*k*k^T.
        # Group equal shapes only during setup. At replay any cells can mix.
        offsets = np.r_[0, _electro_sizes(store).cumsum()]
        self.offsets = torch.as_tensor(offsets, device=self.device, dtype=torch.int32)
        self.matrix = self.zbl.new_zeros(4 if force_only else 10, int(offsets[-1]))
        pos = store._pos_all.to(self.device)
        groups = {}
        for f, key in enumerate(zip(store.kids, store.natoms)):
            groups.setdefault(key, []).append(f)
        for (kid, n), frames in groups.items():
            tab = store.ktab[store.koff[kid] : store.koff[kid + 1]]
            k, w = tab[:, :3], tab[:, 3] * K_C_SP
            factors = [w, *(2 * w * k.T)]
            if not force_only:
                akf = 2 * self.model.ewald.alpha_factor + 2 / k.square().sum(1)
                for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)):
                    factors.append(w * (float(i == j) - akf * k[:, i] * k[:, j]))
            factors = torch.stack(factors).repeat(1, 2)
            # For a fixed XOR mask every lane reads its own row and the
            # matching column in the other tile. Store the two directions
            # together for diagonal tiles and only the lower tile otherwise.
            v = torch.arange(n, device=self.device)
            i, j = torch.where((v[:, None] // 32) >= (v[None, :] // 32))
            rec = (i // 32 * (i // 32 + 1) // 2 + j // 32) * 1024 + ((i ^ j) % 32) * 32 + i % 32
            indices = i * n + j
            chunk = max(1, 8_000_000 // max(1, n * max(n, len(k))))
            for start in range(0, len(frames), chunk):
                sub = frames[start : start + chunk]
                p = torch.cat([pos[store._nat_cum[f] : store._nat_cum[f + 1]] for f in sub])
                phase = (p @ k.T).view(len(sub), n, len(k))
                c, s = phase.cos(), phase.sin()
                cos = torch.cat((c, s), 2)
                sin = torch.cat((s, -c), 2)
                rows = (torch.as_tensor(offsets[sub], device=self.device)[:, None] + rec).flatten()
                for col, weight in enumerate(factors):
                    odd = 1 <= col <= 3
                    raw = ((sin if odd else cos) * weight) @ cos.mT
                    mat = (raw - raw.mT if odd else raw + raw.mT) * 0.5
                    # Interleave (C, Bx, By, Bz) and two virial groups
                    # for the float4/float2 reads in the electrostatic kernels.
                    start_col = (col // 4) * 4
                    block = self.matrix[start_col : start_col + 4]
                    block.view(-1, len(block))[:, col % 4].index_copy_(
                        0, rows, mat.flatten(1).index_select(1, indices).flatten()
                    )

    def electro(self, name, ids, src, dst, *args):
        tiles = (self.atoms + 31) // 32
        if name == "electro":
            # The forward pass accumulates contributions from multiple tiles.
            dst.zero_()
        self.run(
            name,
            128 * (tiles * (tiles + 1) // 2) if name == "electro" else self.atoms * 32,
            len(ids),
            ids,
            self.nat,
            self.offsets,
            self.matrix,
            src,
            dst,
            self.matrix.size(1),
            *args,
        )

    def angular(self, s, fp=None, dw=None):
        mode = 0 if fp is None else 1 if dw is None else 2
        ds = torch.empty_like(s) if mode else None
        y = s.new_empty(len(s), self.model.dim - self.model.dim_radial) if mode != 1 else None
        self.run("angular", self.angular_threads, len(s) // self.atoms, s, fp, dw, y, ds, mode, 0)
        return y, ds

    def forward(self, ids, virial=True, project=True, parameters=None, energy_only=False):
        """One dense batch. Padded atoms carry zero charge, energy and force."""
        m = self.model
        if energy_only:
            virial = False
        if virial and m.charge_mode and self.matrix.size(0) != 10:
            raise ValueError("force-only electrostatic cache cannot compute virials")

        def weight(p):
            return p if parameters is None else parameters.get(p, p)

        ids = ids.to(device=self.device, dtype=torch.int32).contiguous()
        valid = self.mask.index_select(0, ids)
        na = self.targets["natoms"].index_select(0, ids)
        cr = weight(m.c_param_2).transpose(1, 2).contiguous()
        r = _Radial.apply(cr, ids, self.rad)
        s, ga = _Moments.apply(weight(m.c_param_3), ids, self.ang)
        desc = torch.cat((r, _Descriptors.apply(s, self)), 1)
        w0 = torch.stack([weight(net.w0) for net in m.fitting_nets])
        b0 = torch.stack([weight(net.b0) for net in m.fitting_nets])
        heads = torch.stack([weight(net.w1) for net in m.fitting_nets])
        ei, qi, hidden = _Network.apply(desc, w0, b0, heads, ids, self)
        relative_ei = ei if energy_only else None
        ei = ei - weight(m.b1)
        qi = qi * valid
        total_q = qi.sum(1)
        if m.charge_mode:
            charge = self.targets["charge"].index_select(0, ids)
            q = (qi + ((charge - total_q) / na)[:, None]) * valid
            if energy_only:
                ee = _ElectroEnergy.apply(q, ids, self)
                if m.ewald.self_energy:
                    ee = ee - (K_C_SP * m.ewald.alpha / np.sqrt(np.pi)) * (q * q).sum(1)
            else:
                potential, fe, ve = _Electro.apply(q, ids, self, virial)
                if m.ewald.self_energy:
                    potential = potential - (K_C_SP * m.ewald.alpha / np.sqrt(np.pi)) * q
                ee = (q * potential).sum(1)
                d = 2 * potential
                if project:
                    d = d - (d.sum(1) / na)[:, None]
        else:
            d = torch.zeros_like(qi)
            ee = torch.zeros_like(total_q)
        if energy_only:
            ref = m.forward_reference
            zbl = self.zbl.index_select(0, ids)
            absolute = ei + zbl
            if ref is not None:
                absolute = absolute + ref[self.types.index_select(0, ids)]
            relative = (relative_ei + zbl) * valid
            return {"Etot": (absolute * valid).sum(1) + ee,
                    "Ei_relative": relative, "E_elec": ee,
                    "E_relative": relative.sum(1) + ee}
        fp = _Response.apply(hidden, d, w0, heads, ids, self)
        rad, ang = fp.split((m.dim_radial, m.dim - m.dim_radial), 1)
        w = _Weights.apply(s, ang, self)
        fr, vr = _RadialForces.apply(cr, rad, ids, self.rad, virial)
        fa, va = _Forces.apply(w, ga, ids, self.ang, virial)
        force = (fr + fa).view(len(ids), self.atoms, 3)
        if self.zbl_force is not None:
            force = force + self.zbl_force.index_select(0, ids)
        if m.charge_mode:
            force = force + fe
        vs = None
        if virial:
            vs = vr + va.view(len(ids), self.atoms, 9).sum(1)
            if self.zbl_virial is not None:
                vs = vs + self.zbl_virial.index_select(0, ids)
            if m.charge_mode:
                vs = vs + ve.index_select(1, self.full)
        ref = m.forward_reference
        absolute = ei + self.zbl.index_select(0, ids)
        if ref is not None:
            absolute = absolute + ref[self.types.index_select(0, ids)]
        et = (absolute * valid).sum(1) + ee
        return dict(
            Etot=et,
            Ei=absolute,
            E_elec=ee,
            forces=force,
            v_sys=vs,
            q=qi,
            total_q=total_q,
            descriptors=desc.view(len(ids), self.atoms, -1),
        )


class _Descriptors(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, cache):
        ctx.cache = cache
        ctx.save_for_backward(s)
        return cache.angular(s)[0]

    @staticmethod
    def backward(ctx, grad):
        (s,) = ctx.saved_tensors
        return ctx.cache.angular(s, grad.contiguous())[1], None


class _Weights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, fp, cache):
        ctx.cache = cache
        fp = fp.contiguous()
        ctx.save_for_backward(s, fp)
        return cache.angular(s, fp)[1]

    @staticmethod
    def backward(ctx, grad):
        s, fp = ctx.saved_tensors
        dp, ds = ctx.cache.angular(s, fp, grad.contiguous())
        return ds, dp, None


def _electro_sizes(store):
    """Use one 32 x 32 tile per unordered block pair, including the diagonal."""
    tiles = (np.asarray(store._nat, dtype=np.int64) + 31) // 32
    return tiles * (tiles + 1) // 2 * 1024


def cache_bytes(model, store, batch_size, *, force_only=False):
    """Estimate resident geometry and reserve scratch for graph capture."""
    pr, pa = int(store._nrad.sum()), int(store._nang.sum())
    nr, na = model.n_max_radial + 1, model.n_max_angular + 1
    kr, ka = model.basis_size_radial + 1, model.basis_size_angular + 1
    matrix = (4 if force_only else 10) * int(_electro_sizes(store).sum()) if model.charge_mode else 0
    fields = [
        pr * (6 + 2 * kr),
        store.n * int(store._nat.max()) * model.num_types * (kr + 1),
        pa * (8 + 2 * ka + (2 * model.num_lm if model.num_lm > 32 else 0)),
        matrix,
        store.n * (3 * int(store._nat.max()) + 9) * int(model.zbl is not None),
        store.n * int(store._nat.max()) * (16 + 2 * model.num_types),
        store.n * 2 * (model.num_types**2 + int(store._nang.max()) // 128),
        store.n * 3 * (int(store._nat.max()) // 16 + model.num_types),
    ]
    if _center_path(model):
        fields.extend((2 * pr, 2 * pa, 2 * store.n * (int(store._nat.max()) + 1)))
    words = sum(fields)
    # Keep kernel indexing signed int32, including the padded workspaces.
    peak = batch_size * int(store._nat.max())
    scratch = (
        batch_size * (int(store._nrad.max()) + int(store._nang.max()) * (na * 4 + model.num_lm + 1))
        + peak
        * (
            model.num_types * kr * 2
            + na * model.num_lm * 5
            + model.dim * 16
            + model.num_neurons * 10
        )
        + model.num_types**2 * (nr * kr + na * ka)
    )
    if _center_path(model):
        scratch += 4 * batch_size * (int(store._nrad.max()) + int(store._nang.max()))
    if max(fields) >= 2**31 or scratch >= 2**31 or batch_size > 65535:
        raise ValueError("geometry or scratch exceeds CUDA indexing limits")
    return 4 * (words + scratch)


def _check_inputs(model, store, validation, batch_size, *, auxiliary=False, force_only=False):
    if store.device.type != "cuda" or torch.version.hip or store.dtype != torch.float32:
        raise ValueError("requires NVIDIA CUDA and float32")
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError("the cached kernels use floating-point atomic reductions")
    if torch.is_autocast_enabled():
        raise ValueError("autocast is incompatible with the FP32 geometry cache")
    if torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("requires full FP32 matrix multiplication")
    if model.c_param_3 is None or model.l_max_3b < (2 if model.has_q_222 or model.has_q_112 else 1):
        raise ValueError("unsupported angular channels")
    if model.num_types > 128:
        raise ValueError("too many species for the fitting parameter table")
    if model.num_neurons > 128 or model.dim > 256 or model.num_lm > 80:
        raise ValueError("network too wide for fused kernels")
    stores = [s for s in (store, validation) if s is not None]
    for s in stores:
        if s.neighbor_mode != "compact":
            raise ValueError("requires compact neighbors")
        if not auxiliary and (s.n_energy != s.n or s.n_forces != s.n or s.n_virial not in (0, s.n)):
            raise ValueError(
                "requires full energy and force labels and uniform virial availability"
            )
    if (
        max(
            model.n_max_radial,
            model.n_max_angular,
            model.basis_size_radial,
            model.basis_size_angular,
        )
        > 15
    ):
        raise ValueError("basis or channels too large for fused kernels")
    estimate = sum(cache_bytes(model, s, min(batch_size, s.n), force_only=force_only) for s in stores)
    free, _ = torch.cuda.mem_get_info(store.device)
    reusable = torch.cuda.memory_reserved(store.device) - torch.cuda.memory_allocated(store.device)
    if estimate + 768 * 2**20 > 0.9 * (free + reusable):
        raise ValueError(f"insufficient free memory for {estimate/2**30:.2f} GiB plus scratch")
    return stores


def batch_runner(model, store, batch_size, existing=None):
    """Prepare kernels for one worst-case fixed-size streaming batch."""
    from types import SimpleNamespace
    from .kernels import Kernels, _groups

    if (model.charge_mode or model.zbl is not None or not store.n
            or len(set(store.natoms)) != 1):
        raise ValueError("streaming CUDA requires fixed-size ordinary NEP without ZBL")
    n, a = min(batch_size, store.n), store.natoms[0]
    worst = SimpleNamespace(n=n, _nat=np.full(n, a, dtype=np.int64),
                            _nrad=np.full(n, int(store._nrad.max()), dtype=np.int64),
                            _nang=np.full(n, int(store._nang.max()), dtype=np.int64),
                            device=store.device, dtype=store.dtype, neighbor_mode=store.neighbor_mode)
    _check_inputs(model, worst, None, n, auxiliary=True)
    if existing is not None:
        if existing.model is not model or existing.device != store.device or existing.atoms != a:
            raise ValueError("incompatible auxiliary CUDA geometry")
    result = object.__new__(Geometry)
    result.model, result.device, result.atoms = model, store.device, a
    result.run = existing.run if existing is not None else Kernels(store.device, model, a)
    result.type_ids = store._at_all.view(store.n, a).to(store.device, torch.int32)
    result.mask = torch.ones((store.n, a), dtype=torch.bool, device=store.device)
    result.rad = SimpleNamespace()
    result._species_layout(store.n)
    result.angular_threads = ((a * (model.n_max_angular + 1) + 31) // 32) * 32 * len(_groups(model))
    result.full = torch.tensor([0, 3, 5, 3, 1, 4, 5, 4, 2], device=store.device)
    return result


def precompile(model, store, validation, batch_size):
    """Hide compilation behind scaler and optimizer initialization."""
    from concurrent.futures import ThreadPoolExecutor

    stores = _check_inputs(model, store, validation, batch_size)
    arch = "%d%d" % torch.cuda.get_device_capability(store.device)
    shapes = sorted(set(int(s._nat.max()) for s in stores))

    def build():
        from .kernels import compile_model

        for atoms in shapes:
            compile_model(arch, model, atoms)

    pool = ThreadPoolExecutor(max_workers=1)
    job = pool.submit(build)
    pool.shutdown(wait=False)
    return job


def prepare(model, store, validation, batch_size, compilation=None):
    """Prepare both splits before any training steps, or report a fallback."""
    _check_inputs(model, store, validation, batch_size)
    train = Geometry(model, store, compilation)
    valid = Geometry(model, validation) if validation is not None else None
    return train, valid


class ValidationGraph:
    """Replay validation without building a Python op graph for each batch.

    The validation split never shuffles. Keep a fixed validation batch size
    across optimizer stages and apply the current loss weights after reduction.
    """

    @torch.no_grad()
    def __init__(self, cache, size, lambdas, type_weight):
        self.cache = cache
        self.type_weight = type_weight
        n = len(cache.nat)
        size = min(n, size)
        idx = torch.arange(((n + size - 1) // size) * size, device=cache.device, dtype=torch.int32)
        self.groups = idx.clamp_max(n - 1).split(size)
        self.masks = (idx < n).float().split(size)
        self.ids = self.groups[0].clone()
        self.active = self.masks[0].clone()

        self.packed = PackedStep(cache, lambdas, type_weight)

        def step():
            return self.packed(self.ids, self.active, train=False)

        with torch.cuda.device(cache.device):
            self.graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=cache.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                step()
                stream.synchronize()
                self.graph.capture_begin()
                try:
                    self.stats = step()
                finally:
                    self.graph.capture_end()
            torch.cuda.current_stream().wait_stream(stream)

    @torch.no_grad()
    def __call__(self, lambdas):
        total = torch.zeros_like(self.stats)
        for ids, mask in zip(self.groups, self.masks):
            self.ids.copy_(ids)
            self.active.copy_(mask)
            self.graph.replay()
            total.add_(self.stats)
        return _metrics(total, lambdas)


class StepGraph:
    """Capture training on a side stream. For fused AdamW use its device
    overflow flag to skip nonfinite steps, avoiding a host sync per batch.
    Keep the optimizer's tensors and checkpoint format unchanged.
    """

    def __init__(self, cache, size, lambdas, type_weight, max_norm, *, warmup=True, optim=None, ion=None):
        self.cache = cache
        self.ion = ion
        self.ids = torch.zeros(size, device=cache.device, dtype=torch.int32)
        self.active = torch.ones(size, device=cache.device, dtype=torch.float32)
        self.lambdas = lambdas
        self.type_weight = type_weight
        self.max_norm = max_norm
        self.optimizer = None
        if (
            type(optim) is torch.optim.AdamW
            and all(group.get("fused") for group in optim.param_groups)
            and getattr(optim, "_step_supports_amp_scaling", False)
        ):
            self.optimizer = optim
            self.bad = self.active.new_zeros(())
            self.lrs = [self.active.new_tensor(g["lr"]) for g in optim.param_groups]
        if ion is not None and self.optimizer is None:
            raise ValueError("ion loss requires fused AdamW")
        self.params = [p for p in cache.model.parameters() if p.requires_grad]
        # The packed loss normalizes over the active frames in each block.
        # Bound this loop and retain autograd for partially frozen models.
        supported = size <= 64 and len(self.params) == 2 + cache.model.num_types * 3
        if ion is not None and getattr(ion, "packed_ready", False) and cache is not ion.native_geometry:
            raise ValueError("packed ion loss requires its native geometry cache")
        self.packed = PackedStep(cache, lambdas, type_weight) if supported and (ion is None or getattr(ion, "packed_ready", False)) else None
        if self.packed is not None:
            self.packed.ion = ion
        # The packed graph can read the entire shuffled epoch directly.
        # Reserve one extra padded row and two integers for cursor and end.
        self.order = None
        if self.packed is not None and ion is None:
            self.order = self.ids.new_zeros(2 + cache.nat.numel() + size)
            self.packed.order = self.order
        self.accumulate = self.packed is not None and self.optimizer is not None
        if self.accumulate:
            self.stats = self.active.new_zeros(len(STAT_NAMES))
        with torch.cuda.device(cache.device):
            self._capture(warmup)

    def _capture(self, warmup):
        cache = self.cache
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=cache.device)
        stream.wait_stream(torch.cuda.current_stream(cache.device))
        with torch.cuda.stream(stream):
            # The first stage loads every kernel and initializes cuBLAS.
            # A change in the batch length only changes the launch grids.
            if warmup:
                self._step()
            else:
                cache.model.zero_grad(set_to_none=True)
            if self.optimizer is not None:
                # Allocate Adam state outside capture. A skipped step changes
                # neither the weights nor the counters, including on restart.
                for p in (p for group in self.optimizer.param_groups for p in group["params"]):
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                self._adam(self.bad.new_ones(()))
            # Warm-up runs on this stream. Capture directly to avoid a
            # process-wide garbage collection at every stage change.
            update = self._packed_update() if self.accumulate and self.ion is None else None
            stream.synchronize()
            torch.cuda.empty_cache()
            self.graph.capture_begin()
            try:
                if self.accumulate:
                    self.stats, skip = self.packed(
                        self.ids,
                        self.active,
                        clip=(self.max_norm, self.bad, self.stats),
                        update=update,
                    )
                    if skip is not None:
                        if self.ion is not None:
                            self.ion.graph_success(skip == 0)
                        self._adam(skip)
                else:
                    self.stats, self.finite = self._step()
                    if self.ion is not None:
                        self.ion.graph_success(self.finite)
                    if self.optimizer is not None:
                        skip = (~self.finite).float()
                        self._adam(skip)
                        self.bad.add_(skip)
            finally:
                self.graph.capture_end()
        torch.cuda.current_stream(cache.device).wait_stream(stream)

    def _packed_update(self):
        # The pointer table must fit within CUDA's 4 KiB kernel argument
        # limit on older drivers. Preserve the native optimizer for other
        # parameter layouts, dtypes, devices and AdamW variants.
        model = self.cache.model
        opt = self.optimizer
        group = opt.param_groups[0]
        if len(opt.param_groups) != 1 or model.num_types > 32 or group["amsgrad"] or group["maximize"]:
            return None
        weights = sum(self.packed.weights, ()) + (model.c_param_2, model.c_param_3)
        if len(group["params"]) != len(weights) or set(group["params"]) != set(weights):
            return None
        state = weights + tuple(
            opt.state[p][k] for k in ("exp_avg", "exp_avg_sq", "step") for p in weights
        )
        if any(
            t.device != self.lrs[0].device or t.dtype != torch.float32 or not t.is_contiguous()
            for t in state
        ):
            return None
        return (state, self.lrs[0], *map(float, (group["weight_decay"], *group["betas"], group["eps"])))

    def _adam(self, skip):
        # The fused optimizer supports a device learning rate and overflow
        # flag. Restore the host options for the scheduler and state_dict.
        opt = self.optimizer
        saved = [(g["lr"], g["capturable"]) for g in opt.param_groups]
        for group, lr in zip(opt.param_groups, self.lrs):
            group["lr"], group["capturable"] = lr, True
        opt.found_inf = skip
        try:
            opt.step()
        finally:
            del opt.found_inf
            for group, settings in zip(opt.param_groups, saved):
                group["lr"], group["capturable"] = settings

    def _step(self):
        cache, ids, active = self.cache, self.ids, self.active
        for p in self.params:
            p.grad = None
        if self.packed is not None:
            stats = self.packed(ids, active)
        else:
            # Use fresh autograd leaves on the capture stream. Aliases share
            # storage with the optimizer, but no AccumulateGrad node with
            # any preceding eager computation on the default stream.
            leaves = {p: p.detach().requires_grad_() for p in self.params}
            loss, stats = objective(
                cache, ids, active, self.lambdas, self.type_weight, parameters=leaves, ion=self.ion
            )
            grads = torch.autograd.grad(loss, tuple(leaves.values()))
            for p, grad in zip(self.params, grads):
                p.grad = grad.contiguous()
        if self.max_norm > 0:
            norm = torch.nn.utils.clip_grad_norm_(self.params, self.max_norm)
        else:
            norm = torch.stack([p.grad.norm() for p in self.params]).norm()
        return stats, torch.isfinite(norm)

    def epoch(self, chunks, optim, on_submitted=None):
        sums = self.stats.zero_() if self.accumulate else torch.zeros_like(self.stats)
        bad = 0
        if self.optimizer is not None:
            if optim is not self.optimizer:
                raise ValueError("the captured optimizer has changed")
            self.bad.zero_()
            for lr, group in zip(self.lrs, optim.param_groups):
                lr.fill_(group["lr"])
        # Transfer the full permutation once. Unused rows of the final
        # batch duplicate a valid frame but have zero weight and count.
        size = len(self.ids)
        if isinstance(chunks, np.ndarray) and chunks.ndim == 1:
            # Training passes a flat permutation. Only its tail needs padding.
            order = chunks
            plan = np.empty(((len(order) + size - 1) // size, size), dtype=np.int32)
            plan.ravel()[: len(order)] = order
            tail = len(order) % size
            partial = {}
            if tail:
                plan[-1, tail:] = plan[-1, 0]
                partial[len(plan) - 1] = tail
        else:
            # Callers providing pre-grouped frames can have several short rows.
            plan = np.empty((len(chunks), size), dtype=np.int32)
            partial = {}
            for i, (row, chunk) in enumerate(zip(plan, chunks)):
                row[: len(chunk)] = chunk
                if len(chunk) < size:
                    row[len(chunk) :] = chunk[0]
                    partial[i] = len(chunk)
        # A caller may also supply more rows than fit in the cached plan.
        if self.order is not None and 2 + plan.size <= self.order.numel():
            data = np.empty(2 + plan.size, dtype=np.int32)
            data[:2] = 2, data.size
            data[2:] = plan.ravel()
            self.order[: data.size].copy_(torch.from_numpy(data), non_blocking=True)
            batches = None
        else:
            batches = torch.from_numpy(plan).to(self.ids.device, non_blocking=True).unbind()
        self.active.fill_(1)
        for i in range(len(plan)):
            if batches is not None:
                self.ids.copy_(batches[i])
            used = partial.get(i, size)
            if used < size:
                self.active[used:].zero_()
            self.graph.replay()
            if self.optimizer is None:
                if self.finite:
                    optim.step()
                else:
                    bad += 1
            if not self.accumulate:
                sums.add_(torch.where(self.finite, self.stats, torch.zeros_like(self.stats)))
            if used < size:
                self.active.fill_(1)
        # Formatting models holds the GIL. Start it only after the GPU
        # has the full epoch queued, before waiting for the result.
        if on_submitted is not None:
            on_submitted()
        if self.optimizer is not None:
            bad = int(self.bad.item())
        if self.accumulate:
            sums = sums.clone()
        return dict(zip(STAT_NAMES, sums.unbind())), bad


STAT_NAMES = ("E", "F", "V", "Q", "nE", "nF", "nV", "nQ", "qmag", "b1_num", "b1_den")


class _Errors(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e, f, v, q, raw, ids, active, tw, cache, training):
        data = cache.targets
        if tw is not None and (tw.dtype != torch.float32 or tw.numel() < cache.model.num_types):
            raise ValueError("type_weight needs one FP32 weight per element")
        tw = tw.contiguous() if tw is not None else None
        args = (
            ids,
            cache.nat,
            cache.type_ids,
            active,
            tw,
            data["weight"],
            data["energy"],
            data["forces"],
            data["virial"],
            data["charge"],
            e,
            f,
            v,
            q,
        )
        rows = e.new_empty(len(ids), len(STAT_NAMES))
        cache.run("errors", 128, len(ids), *args, raw, rows, int(training))
        ctx.cache = cache
        ctx.training = training
        ctx.save_for_backward(*args)
        return rows.sum(0)

    @staticmethod
    def backward(ctx, grad):
        args = ctx.saved_tensors
        e, f, v, q = args[-4:]
        de, df, dq = torch.empty_like(e), torch.empty_like(f), torch.empty_like(q)
        dv = torch.empty_like(v) if v is not None else None
        ctx.cache.run(
            "errors_grad", 128, len(e), *args, grad.contiguous(), de, df, dv, dq, int(ctx.training)
        )
        return de, df, dv, dq, None, None, None, None, None, None


def objective(
    cache, ids, active, lambdas, type_weight, training=True, outputs=None, parameters=None, ion=None
):
    if active.shape != ids.shape or ids.ndim != 1 or active.dtype != torch.float32:
        raise ValueError("expected one FP32 mask entry per frame")
    ids = ids.to(device=cache.device, dtype=torch.int32).contiguous()
    out = cache.forward(ids, virial=cache.has_virial, parameters=parameters)
    if outputs is not None:
        outputs.append((out["Etot"], out["q"], out["forces"], out["v_sys"]))
    stats = _Errors.apply(
        out["Etot"],
        out["forces"],
        out["v_sys"],
        out["total_q"],
        out["q"],
        ids,
        active,
        type_weight,
        cache,
        training,
    )
    se, sf, sv, sq, ne, nf = stats[:6].unbind()
    loss = (
        lambdas["lambda_e"] * (se / ne)
        + lambdas["lambda_f"] * (sf / nf)
        + lambdas["lambda_v"] * (sv / ne)
        + lambdas["lambda_q"] * (sq / ne)
    )
    if ion is not None:
        loss = loss + ion.graph_loss(ids, active, out, parameters, lambdas["lambda_f"], lambdas["lambda_e"])
    return loss, stats.detach()


@torch.no_grad()
def _predict_full_groups(cache, groups, lambdas, tw, outputs):
    """Capture a fixed-shape prediction once, keeping the final partial group eager."""
    with torch.cuda.device(cache.device):
        stream = torch.cuda.Stream(device=cache.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            ids = groups[0].clone()
            active = torch.ones_like(ids, dtype=torch.float32)
            objective(cache, ids, active, lambdas, tw, training=False)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            captured = []
            graph.capture_begin()
            try:
                _, stats = objective(
                    cache, ids, active, lambdas, tw, training=False, outputs=captured
                )
            finally:
                graph.capture_end()
        torch.cuda.current_stream().wait_stream(stream)
        # Replays overwrite the same buffers. Snapshot the results before
        # submitting another group, in exactly the original frame order.
        totals = []
        for group in groups:
            ids.copy_(group)
            graph.replay()
            totals.append(stats.clone())
            outputs.append(tuple(x.clone() if x is not None else None for x in captured[0]))
    return totals


@torch.no_grad()
def evaluate(cache, batch_size, lambdas, type_weight, outputs=None):
    ids = torch.arange(getattr(cache, "native_count", len(cache.nat)), dtype=torch.int32, device=cache.device)
    groups = ids.split(batch_size)
    full = len(ids) // batch_size
    totals = []
    if outputs is not None and full >= 32:
        totals = _predict_full_groups(cache, groups[:full], lambdas, type_weight, outputs)
        groups = groups[full:]
    for group in groups:
        active = torch.ones_like(group, dtype=torch.float32)
        _, stats = objective(
            cache, group, active, lambdas, type_weight, training=False, outputs=outputs
        )
        totals.append(stats)
    return _metrics(torch.stack(totals).sum(0), lambdas)


def _metrics(total, lambdas):
    sums = dict(zip(STAT_NAMES, total.tolist()))
    values = {k: (sums[k] / max(1, sums["n" + k])) ** 0.5 for k in "EFVQ"}
    return dict(
        loss=sum(lambdas["lambda_" + k.lower()] * values[k] ** 2 for k in values),
        rmse_e=values["E"],
        rmse_f=values["F"],
        rmse_v=values["V"],
        rmse_q=values["Q"],
        q_mag=sums["qmag"] / sums["nF"],
    )
