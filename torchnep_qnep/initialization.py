"""Optional initialization of radial bases and fitting networks."""
import torch
from torchnep import ops


@torch.no_grad()
def _radial_gram(c, store):
    nt, _, _, width = c.shape
    gram = torch.zeros((nt, nt, width, width), device=store.device, dtype=store.dtype)
    for start in range(0, store.n, 64):
        batch = store.collate(list(range(start, min(start + 64, store.n))))
        types = batch["atom_types"].long()
        i, j = batch["pair_i_rad"].long(), batch["pair_j_rad"].long()
        sums = torch.zeros((types.numel() * nt, width), device=store.device, dtype=store.dtype)
        sums.index_add_(0, i * nt + types[j], batch["fk_rad"])
        sums = sums.reshape(-1, nt, width)
        for center in range(nt):
            x = (sums * (types == center)[:, None, None]).transpose(0, 1)
            gram[center] += x.transpose(1, 2) @ x
    return gram.cpu().to(c.dtype)


@torch.no_grad()
def orthogonalize_radial(model, store=None, ridge=None):
    c = model.c_param_2
    if c.shape[-2] > c.shape[-1]:
        raise ValueError("radial basis has more rows than columns")
    source = c.detach().cpu()
    l = None
    if ridge is not None and ridge > 0:
        if store is None or not store.n:
            raise ValueError("a nonempty training store is required for radial metric")
        g = _radial_gram(c, store)
        scale = g.diagonal(dim1=-2, dim2=-1).mean(-1)
        eye = torch.eye(source.shape[-1], dtype=source.dtype)
        valid = torch.isfinite(g).all(dim=-1).all(dim=-1) & (scale > 0)
        safe = torch.where(valid[..., None, None], g + ridge * scale[..., None, None] * eye, eye)
        l, info = torch.linalg.cholesky_ex(safe)
        valid = valid & (info == 0)
        l = torch.where(valid[..., None, None], l, eye)
    transformed = source if l is None else source @ l
    q, r = torch.linalg.qr(transformed.transpose(-1, -2), mode="reduced")
    signs = torch.where(r.diagonal(dim1=-2, dim2=-1) < 0, -1, 1)
    rows = (q * signs.unsqueeze(-2)).transpose(-1, -2)
    if l is not None:
        solved = torch.linalg.solve_triangular(l.transpose(-1, -2), rows.transpose(-1, -2), upper=True).transpose(-1, -2)
        solved = solved / solved.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(rows.dtype).tiny)
        rows = torch.where(valid[..., None, None], solved, rows)
    c.copy_((rows * source.norm(dim=-1, keepdim=True)).to(c.device))


@torch.no_grad()
def standardize_descriptors(model, store, batch_size, backend):
    if not store.n:
        raise ValueError("cannot initialize descriptors from an empty store")
    q_min = torch.full((model.dim,), float("inf"), device=store.device, dtype=store.dtype)
    q_max = torch.full_like(q_min, float("-inf"))
    shape = (len(model.fitting_nets), model.dim)
    counts = torch.zeros((shape[0], 1), device=store.device, dtype=store.dtype)
    means = torch.zeros(shape, device=store.device, dtype=store.dtype)
    m2s = torch.zeros_like(means)
    for start in range(0, store.n, batch_size):
        batch = store.collate(list(range(start, min(start + batch_size, store.n))))
        q = ops.compute_descriptors_cached(
            batch["fk_rad"], batch["fk_ang"], batch["blm"],
            batch["pair_i_rad"], batch["pair_j_rad"],
            batch["pair_i_ang"], batch["pair_j_ang"], batch["atom_types"],
            batch["N"], model.c_param_2, model.c_param_3,
            model.n_max_radial, model.n_max_angular, model.l_max_3b,
            model.has_q_222, model.has_q_1111, model.has_q_112,
            model.num_lm, model._c3b, model._c4b, model._c5b, model._c4b2,
            store.dtype, store.device, backend=backend,
            has_q_123=model.has_q_123, has_q_233=model.has_q_233,
            has_q_134=model.has_q_134)
        batch_min, batch_max = torch.aminmax(q, dim=0)
        q_min = torch.minimum(q_min, batch_min)
        q_max = torch.maximum(q_max, batch_max)
        types = batch["atom_types"].long()
        n = torch.zeros_like(counts).index_add_(0, types, torch.ones((q.shape[0], 1), device=q.device, dtype=q.dtype))
        sums = torch.zeros_like(means).index_add_(0, types, q)
        mean = sums / n.clamp_min(1)
        centered = q - mean[types]
        m2 = torch.zeros_like(m2s).index_add_(0, types, centered.square())
        total = counts + n
        delta = mean - means
        denominator = total.clamp_min(1)
        m2s += m2 + delta.square() * counts * n / denominator
        means += delta * n / denominator
        counts = total
    ranges = q_max - q_min
    threshold = torch.maximum(torch.full_like(ranges, 1e-10),
                              torch.maximum(q_min.abs(), q_max.abs()) * (8 * torch.finfo(store.dtype).eps))
    active = ranges > threshold
    scaler = torch.where(active, ranges.clamp_min(threshold).reciprocal(), 1.0)
    model.q_scaler.copy_(scaler)
    std = (m2s / counts.clamp_min(1)).sqrt()
    denominator = torch.maximum(std, ranges / 6)
    gain = torch.where(active & (counts > 0), ranges / denominator.clamp_min(torch.finfo(store.dtype).tiny), 1.0)
    for species, net in enumerate(model.fitting_nets):
        updated = net.w0 * gain[species, :, None]
        old_norm = net.w0.norm()
        new_norm = updated.norm()
        factor = torch.where(new_norm > 0, old_norm / new_norm.clamp_min(torch.finfo(store.dtype).tiny), 1.0)
        net.w0.copy_(updated * factor)
        net.b0.add_((means[species] * scaler) @ net.w0)
