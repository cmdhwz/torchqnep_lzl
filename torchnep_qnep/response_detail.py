"""Optional validation statistics in the parent ion-target frame."""
from itertools import product
from math import sqrt

import numpy as np
import torch


def _minimum_image(delta, cell):
    inv = np.linalg.inv(cell)
    frac = delta @ inv
    wrapped = (frac - np.rint(frac)) @ cell
    if not np.count_nonzero(cell - np.diag(np.diag(cell))):
        return wrapped
    best = wrapped.copy()
    distance = np.linalg.norm(best, axis=1)
    # Every closer image lies within the wrapped distance, even for LR targets.
    bound = np.floor(distance.max() * np.linalg.norm(inv, axis=0) + .5 + 1e-12).astype(int)
    for shift in product(*(range(-n, n + 1) for n in bound)):
        dr = wrapped + shift @ cell
        radius = np.linalg.norm(dr, axis=1)
        closer = radius < distance
        best[closer] = dr[closer]
        distance[closer] = radius[closer]
    return best


class ResponseDetail:
    def __init__(self, radii):
        from .ion_loss import _CHANNELS, _GROUPS, _II

        if (not isinstance(radii, dict) or not radii or
                any(k not in (*_GROUPS, *_II) or type(r) not in (int, float)
                    or not 0 < r < np.inf for k, r in radii.items())):
            raise ValueError("Expected finite positive response radii keyed by directed pair")
        self.columns = [(4*i+j, channel, name, radii[name])
                        for i, channel in enumerate(_CHANNELS)
                        for j, name in enumerate(_GROUPS if i < 2 else _II) if name in radii]
        self.targets = {}
        self.totals = {}

    def add(self, idx, displacement, masks, cell, device, dtype):
        targets = []
        for col, channel, name, cutoff in self.columns:
            if col >= masks.shape[1]:
                continue
            atoms = np.flatnonzero(masks[:, col])
            if not len(atoms):
                continue
            dr = _minimum_image(displacement[atoms], cell)
            radius = np.linalg.norm(dr, axis=1)
            if not (radius > 0).all():
                raise ValueError("Undefined ion-target axis for coincident atoms")
            unit = torch.as_tensor(dr / radius[:, None], device=device, dtype=dtype)
            bins = torch.as_tensor(np.stack((radius <= cutoff, radius > cutoff)),
                                   device=device, dtype=dtype)
            targets.append(((channel, name), torch.as_tensor(atoms, device=device), unit, bins))
        self.targets[idx] = targets

    @torch.no_grad()
    def accumulate(self, idx, pred, ref):
        for key, atoms, unit, bins in self.targets[idx]:
            target = ref.index_select(0, atoms)
            error = pred.index_select(0, atoms) - target
            parallel = (error * unit).sum(1)
            transverse = error - parallel[:, None]*unit
            stats = bins @ torch.stack((torch.ones_like(parallel), parallel.square(),
                                        transverse.square().sum(1), target.square().sum(1)), 1)
            self.totals[key] = self.totals.get(key, 0) + stats

    def finish(self):
        result = {}
        if not self.totals:
            return result
        stats = torch.stack(list(self.totals.values()))
        packed = torch.cat((stats, stats.sum(1, keepdim=True)), 1).tolist()
        for (channel, name), rows in zip(self.totals, packed):
            group = result.setdefault(channel, {})[name] = {}
            for region, (n, p, t, norm) in zip(("inner", "outer", "all"), rows):
                group[region] = dict(atoms=int(n), rmse=sqrt((p+t)/(3*n)) if n else None,
                                     parallel_rmse=sqrt(p/n) if n else None,
                                     transverse_rmse=sqrt(t/(2*n)) if n else None,
                                     relative=sqrt((p+t)/norm) if norm else None)
        self.totals.clear()
        return result
