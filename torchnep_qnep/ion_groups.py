"""Cluster-aware static ion and hydration-shell groups."""
import numpy as np


def cluster_masks(frame, shells, r_ct, shared_shell, distances, sharing_weights=(1., 1.5, 2.)):
    names = np.asarray(frame["species"])
    pos, cell = frame["positions"], frame["cell"]
    masks = np.zeros((len(pos), 12), dtype=np.float32)
    ion_names = ("Na", "Cl")
    for a, name in enumerate(ion_names):
        for i in np.flatnonzero(names == name):
            opposite = pos[names == ion_names[1-a]]
            degree = np.count_nonzero(distances(opposite - pos[i], cell, r_ct) < r_ct)
            masks[i, 2*a + (degree >= 2)] = 1
    if not shells:
        return masks

    multiplicity = np.zeros(len(pos), dtype=int)
    species_count = np.zeros(len(pos), dtype=int)
    for a, ion in enumerate(ion_names):
        centers = pos[names == ion]
        for b, target in enumerate(("O", "H")):
            lo, hi = shells[f"{ion}-{target}"]
            near = np.zeros(len(pos), dtype=int)
            outer = np.zeros(len(pos), dtype=bool)
            for center in centers:
                d = distances(pos - center, cell, hi)
                near += d <= lo
                outer |= d <= hi
            selected = names == target
            inner = selected & (near > 0)
            masks[:, 4 + 4*a + 2*b] = inner
            masks[:, 5 + 4*a + 2*b] = selected & outer & ~inner
            multiplicity += near * selected
            species_count += inner
    if shared_shell:
        weight = np.where(multiplicity >= 3, sharing_weights[2],
                          np.where(multiplicity == 2, sharing_weights[1], sharing_weights[0]))
        weight = weight / np.maximum(species_count, 1)
        masks[:, 4::2] *= weight[:, None]
    return masks


def cluster_values(error, counts, layer_weights, ion_weights=None):
    if ion_weights is None:
        ion_weights = layer_weights
    mse = error / (3 * counts.clamp_min(1e-30))
    ion_counts = counts[:4].view(2, 2)
    ion_weights = (ion_counts > 0) * ion_weights
    ion_sum = ion_weights.sum(1)
    ions = (mse[:4].view(2, 2) * ion_weights).sum(1) / ion_sum.clamp_min(1e-30)
    ion_present = ion_sum > 0
    ion = (ions * ion_present).sum() / ion_present.sum().clamp_min(1)
    shell_counts = counts[4:].view(4, 2)
    shell_weights = (shell_counts > 0) * layer_weights
    shell_sum = shell_weights.sum(1)
    shells = (mse[4:].view(4, 2) * shell_weights).sum(1) / shell_sum.clamp_min(1e-30)
    shell_present = shell_sum > 0
    shell = (shells * shell_present).sum() / shell_present.sum().clamp_min(1)
    return ion, shell
