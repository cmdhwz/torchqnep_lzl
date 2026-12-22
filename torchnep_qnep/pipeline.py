"""Packed forward and reverse passes for fixed-size CUDA graphs.

These operate on the same weights and geometry as fast.Geometry. The
individual operators also have PyTorch autograd implementations there,
used as a reference and for uncaptured evaluation. The packed path keeps
radial and angular columns in one matrix and accumulates parameter
gradients directly into the buffers consumed by AdamW.
"""

import math

import torch

from .model import K_C_SP


class PackedStep:
    def __init__(self, cache, lambdas, type_weight):
        self.cache = cache
        self.order = None
        self.ion = None
        self.lambda_f = float(lambdas["lambda_f"])
        self.lambda_e = float(lambdas["lambda_e"])
        self.side = torch.cuda.Stream(device=cache.device)
        m = cache.model
        if type_weight is not None and (
            type_weight.dtype != torch.float32 or type_weight.numel() < m.num_types
        ):
            raise ValueError("type_weight needs one FP32 weight per element")
        self.tw = type_weight.contiguous() if type_weight is not None else None
        self.coeff = cache.zbl.new_tensor(
            [lambdas["lambda_" + k] for k in "efvq"]
            + [
                (
                    K_C_SP * m.ewald.alpha / math.sqrt(math.pi)
                    if m.charge_mode and m.ewald.self_energy
                    else 0.0
                )
            ]
        )
        self.weights = tuple(zip(*((net.w0, net.b0, net.w1) for net in m.fitting_nets)))

    @torch.no_grad()
    def __call__(self, ids, active, train=True, clip=None, update=None):
        c = self.cache
        m, r, g = c.model, c.rad, c.ang
        native_ids, native_active = ids, active
        selection = None
        if self.ion is not None:
            extra, selection = self.ion.packed_selection()
            if extra is not None:
                ids = torch.cat((ids, extra))
                active = torch.cat((active, active.new_zeros(len(extra))))
        n = len(ids)
        rows = n * c.atoms
        dim = m.dim
        arrays = c.zbl.new_empty
        run = c.run
        targets = c.targets
        ann = (ids, c.locations)
        count = c.atoms * 32
        main = torch.cuda.current_stream(c.device)
        # Both sets of descriptors and both sets of directional
        # derivatives are laid out in the order expected by the ANN.
        x = arrays(rows, dim)
        cr = arrays(r.nt, r.nr, r.nt, r.kr)
        nh = m.num_neurons
        nheads = 2 if m.charge_mode else 1
        w, wt, b, heads = (
            arrays(r.nt, dim, nh),
            arrays(r.nt, nh, dim),
            arrays(r.nt, nh),
            arrays(r.nt, nheads, nh),
        )
        # Initialize gradient accumulators and the force workspace in the
        # same launch that packs the weights. The edge path overwrites all
        # force components and angular virials, so only vr needs clearing.
        ca = m.c_param_3
        virial = c.has_virial
        center = g.edges is not None
        grads = arrays(sum(t.numel() for t in (w, b, heads, cr, ca))) if train else None
        scratch = arrays(3 * rows + (9 * n + 9 * rows if virial else 0))
        f = scratch[: 3 * rows]
        vr = va = None
        if virial:
            vr = scratch[3 * rows : 3 * rows + 9 * n]
            va = scratch[3 * rows + 9 * n :]
        clear = vr if center else scratch
        run(
            "pack_weights",
            max(dim * nh, nheads * nh, r.nr * r.nt * r.kr),
            r.nt,
            sum(self.weights, ()),
            m.c_param_2,
            w,
            wt,
            b,
            heads,
            cr,
            grads,
            grads.numel() if train else 0,
            clear,
            clear.numel() if clear is not None else 0,
            self.order,
            ids,
            n,
        )
        run("radial", c.atoms * 16, n, *ann, cr, r.basis, x, 0, dim)
        s = arrays(rows, g.lm, g.channels)
        ga = arrays(n, 2 * g.channels, g.capacity)
        g.launch("moment", ids, ca, ga)
        g.aggregate(ids, ga, None, s)

        def angular(mode, p=None, v=None, out=None, ds=None):
            run("angular", c.angular_threads, n, s, p, v, out, ds, mode, 1)

        angular(0, out=x)
        scale = m.q_scaler
        hidden = arrays(rows, m.num_neurons)
        e, raw = arrays(rows), arrays(rows)
        fp = arrays(rows, dim)
        fused = not m.charge_mode and nh <= 32 and dim <= 96
        if fused:
            run("fitting_fwd", count, n, *ann, w, wt, b, heads, scale, x, hidden, e, fp)
        else:
            run("ann", count, n, *ann, x, w, b, heads, scale, hidden, e, raw)
        frame = q = h = d = None
        if m.charge_mode:
            # Only qNEP needs a reduction before computing forces. Ordinary
            # NEP sums the atomic energies in the loss kernel instead.
            frame, q = arrays(n, 3), arrays(rows)
            run(
                "charge_shift",
                128,
                n,
                ids,
                c.nat,
                c.type_ids,
                e,
                raw,
                m.forward_reference,
                c.zbl,
                m.b1,
                targets["charge"],
                q,
                frame,
            )
            h, d = arrays(rows, 10), arrays(rows)
            c.electro("electro", ids, q, h, int(virial))
            run("charge_response", 128, n, ids, c.nat, h, q, self.coeff, d, frame)
        if not fused:
            run("response_fwd", count, n, *ann, hidden, d, wt, heads, scale, fp)
        wa = torch.empty_like(s)
        wc = arrays(rows, r.nt * r.kr)
        angular(1, p=fp, ds=wa)
        # Use separate pair buffers on the two streams. A warp gathers
        # their signed contributions once, avoiding concurrent atomics.
        if center:
            center_args = (ids, g.starts, g.rows, g.order, g.pair[1], g.xyz, ga, wa)
            rf = arrays(n, r.capacity, 4)
            af = arrays(n, g.capacity, 4)
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            run("radial_weights", c.atoms * r.nt * r.kr, n, *ann, cr, fp, wc, dim)
            r.pair_op(ids, wc, rf if center else f, vr, None, per_edge=center)
        if center:
            run("center_force", count, n, *center_args, af, va, g.stride, g.capacity)
        else:
            g.launch("force", ids, ga, wa, f, va, compact=True)
        main.wait_stream(self.side)
        if center:
            run(
                "edge_sum",
                count,
                n,
                ids,
                r.starts,
                r.edges.rows,
                r.edges.index,
                rf,
                r.capacity,
                g.starts,
                g.edges.rows,
                g.edges.index,
                af,
                g.capacity,
                f,
            )
        stats = arrays(n, 11)
        de = arrays(n) if train else None
        dq = arrays(n) if train else None
        dv = arrays(n, 9) if train and virial else None
        dv6 = arrays(n, 6) if train and virial else None
        pred = c.zbl.new_zeros(rows * 3) if self.ion is not None else None
        run(
            "frame_loss",
            1,
            n,
            ids,
            c.nat,
            c.type_ids,
            active,
            self.tw,
            targets["weight"],
            targets["energy"],
            targets["forces"],
            targets["virial"],
            targets["charge"],
            e,
            m.forward_reference,
            c.zbl,
            m.b1,
            frame,
            q,
            h,
            f,
            vr,
            va,
            c.zbl_force,
            c.zbl_virial,
            self.coeff,
            stats,
            de,
            dq,
            dv,
            dv6,
            m.b1.grad if train else None,
            pred,
        )
        if not train:
            return stats.sum(0)

        iso_grads = ()
        if self.ion is not None:
            df, iso_grads = self.ion.packed_gradient(native_ids, native_active, pred.view(n, c.atoms, 3), selection, self.lambda_f, self.lambda_e)
            f.add_(df.reshape(-1))

        # df now occupies the original force storage. The reverse pass
        # contracts it and dV with the pair derivatives to obtain dL/dfp.
        db = arrays(rows, r.nt * r.kr)
        direction = arrays(n, r.capacity)
        # The two streams write disjoint descriptor columns of dfp.
        # All temporary buffers stay live until the join below.
        dfp = arrays(rows, dim)
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            r.pair_op(ids, None, f, dv, direction)
            run(
                "radial_direction",
                c.atoms * r.nt * 16,
                n,
                ids,
                r.starts,
                r.rows,
                r.deriv,
                direction,
                db,
                r.capacity,
            )
            run("radial", c.atoms * 16, n, *ann, cr, db, dfp, 1, dim)
        dg = torch.empty_like(ga)
        dw = torch.empty_like(wa)
        if center:
            run("center_back", count, n, *center_args, f, dv, dw, dg, g.stride, g.capacity)
        else:
            aux = arrays(n, g.capacity, g.lm + 1)
            g.launch("adjoint", ids, ga, wa, f, dv, aux, dg, compact=True)
            g.aggregate(ids, ga, aux, dw)
        ds = torch.empty_like(s)
        angular(2, fp, dw, dfp, ds)
        main.wait_stream(self.side)
        dh_head, dh_response = torch.empty_like(hidden), torch.empty_like(hidden)
        dx = arrays(rows, dim)
        dz = torch.empty_like(hidden)
        if fused:
            ge, gq = de, None
            run(
                "fitting_back",
                count,
                n,
                *ann,
                w,
                wt,
                heads,
                scale,
                dfp,
                hidden,
                de,
                dx,
                dz,
                dh_head,
                dh_response,
            )
        else:
            dh, dp = torch.empty_like(hidden), arrays(rows)
            run(
                "response_back",
                count,
                n,
                *ann,
                hidden,
                d,
                w,
                heads,
                scale,
                dfp,
                dh,
                dp,
                dh_head,
                dh_response,
            )
            if m.charge_mode:
                ge, gq = arrays(rows), arrays(rows)
                run("potential_grad", 128, n, ids, c.nat, de, q, dp, ge)
                c.electro("electro_back", ids, q, gq, h, dp, f, dv6)
                run("raw_grad", 128, n, ids, c.nat, de, dq, dp, q, h, self.coeff, gq)
            else:
                # All atoms share the frame's energy derivative.
                ge, gq = de, None
            backward = "ann_back" if m.charge_mode else "ann_back_frame"
            run(backward, count, n, *ann, x, wt, b, heads, scale, hidden, ge, gq, dh, dx, dz)

        angular(3, dx, ds, None, ds)
        # Each trainable matrix receives a contribution from both the
        # forward descriptors and the analytical energy derivatives.
        gw, gb, gh, dcr, dca = grads.split([t.numel() for t in (w, b, heads, cr, ca)])
        for tensors, grad in zip(self.weights, (gw, gb, gh)):
            for param, chunk in zip(tensors, grad.chunk(r.nt)):
                param.grad = chunk.view_as(param)
        ca.grad = dca.view_as(ca)
        group = (ids, r.members, r.tiles)
        nh = (m.num_neurons + 31) // 32
        grid = r.tiles.size(1) * 128
        tiles = nh * ((dim + 15) // 16) + ((r.nt * r.kr + 31) // 32) * ((r.nr + 7) // 8)
        # Network and radial partials use different gradient slots
        # from the angular coefficients. Join before gradient clipping.
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            run(
                "weight_grads",
                grid * tiles,
                n,
                *group,
                x,
                dz,
                dfp,
                dh_response,
                scale,
                r.basis,
                db,
                dx,
                fp,
                gw,
                dcr,
                hidden,
                ge,
                gq,
                dh_head,
                d,
                gb,
                gh,
            )
        m.c_param_2.grad = dcr.view_as(m.c_param_2)
        run(
            "tiles_ang",
            g.tiles.shape[1] * 128,
            n,
            ids,
            g.starts,
            g.pair,
            g.geo,
            g.tiles,
            ds,
            dg,
            dca,
            g.stride,
            g.capacity,
        )
        main.wait_stream(self.side)
        for param, grad in iso_grads:
            if grad is not None:
                param.grad.add_(grad)
        if clip is not None:
            limit, bad, totals = clip
            count = grads.numel()
            if update is not None:
                state, lr, wd, b1, b2, eps = update
                nparts = (count + 511) // 512
                parts = arrays(nparts + len(state) // 4)
                run("adam_parts", nparts * 128, 1, grads, m.b1.grad, parts, count, state)
                run(
                    "adam_step",
                    max(count, 11),
                    1,
                    grads,
                    m.b1.grad,
                    parts,
                    count,
                    float(limit),
                    bad,
                    stats,
                    n,
                    totals,
                    state,
                    lr,
                    wd,
                    b1,
                    b2,
                    eps,
                )
                return totals, None
            parts = arrays((count + 511) // 512)
            skip = arrays(())
            run("norm_parts", parts.numel() * 128, 1, grads, m.b1.grad, parts, count)
            run(
                "clip_step",
                max(count, 11),
                1,
                grads,
                m.b1.grad,
                parts,
                count,
                float(limit),
                skip,
                bad,
                stats,
                n,
                totals,
            )
            return totals, skip
        return stats.sum(0)
