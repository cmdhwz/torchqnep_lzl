"""Fixed-calibration, same-composition relative energy objective."""
import math
from collections import Counter

import numpy as np
import torch


class IsoLoss:
    def __init__(self, spec, frames, store, model, backend):
        self.store, self.model, self.backend = store, model, backend
        self.pairwise_energy = spec.get('pairwise_energy', False)
        if not isinstance(self.pairwise_energy, bool):
            raise ValueError('pairwise_energy must be a bool')
        if any(key not in spec or isinstance(spec[key], bool) for key in ('e0', 'd0')):
            raise ValueError('Iso calibration requires numeric e0 and d0')
        self.e0, self.d0 = float(spec['e0']), float(spec['d0'])
        if not all(math.isfinite(x) and x > 0 for x in (self.e0, self.d0)):
            raise ValueError('Iso calibration scales must be finite and positive')
        self.threshold = float(spec.get('delta_e_min', 0))
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError('Invalid delta_e_min')
        pairs, refs, counts, weights = [], [], [], []
        for pair in spec['pairs']:
            a, b = pair['a'], pair['b']
            if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(frames) for i in (a, b)):
                raise ValueError('Invalid training frame id')
            if a == b:
                raise ValueError('Iso pair must have distinct endpoints')
            x, y = frames[a], frames[b]
            comp = Counter(x['species'])
            n = comp['Na']
            if comp != Counter(y['species']) or n == 0 or n != comp['Cl']:
                raise ValueError('Iso pair composition mismatch')
            if not np.allclose(x['cell'], y['cell'], rtol=0, atol=1e-8) or x['charge'] != y['charge']:
                raise ValueError('Iso pair cell or charge mismatch')
            for key in ('dft_settings', 'relaxation_protocol'):
                if key in x or key in y:
                    if x.get(key) != y.get(key):
                        raise ValueError(f'Iso pair {key} mismatch')
            if x.get('energy') is None or y.get('energy') is None:
                raise ValueError('Iso energy label missing')
            ref = float(x['energy']) - float(y['energy'])
            w = float(pair.get('weight', 1))
            if not math.isfinite(ref) or not math.isfinite(w) or w <= 0:
                raise ValueError('Invalid Iso label or weight')
            pairs.append((a, b)); refs.append(ref); counts.append(n); weights.append(w)
        self.ids = list(dict.fromkeys(i for pair in pairs for i in pair))
        index = {v: i for i, v in enumerate(self.ids)}
        dev, dtype = store.device, store.dtype
        if self.pairwise_energy:
            offsets = {}
            offset = 0
            for frame_id in self.ids:
                offsets[frame_id] = offset
                offset += len(frames[frame_id]['species'])
            fa, fb, aa, ab, ia, ib, segments = [], [], [], [], [], [], []
            for pair_id, (a, b) in enumerate(pairs):
                sa = sorted(range(len(frames[a]['species'])), key=lambda i: frames[a]['species'][i])
                sb = sorted(range(len(frames[b]['species'])), key=lambda i: frames[b]['species'][i])
                for i, j in zip(sa, sb):
                    fa.append(index[a]); fb.append(index[b]); aa.append(i); ab.append(j)
                    ia.append(offsets[a] + i); ib.append(offsets[b] + j); segments.append(pair_id)
            self.atom_indices = tuple(torch.tensor(v, device=dev, dtype=torch.long)
                                      for v in (fa, fb, aa, ab, ia, ib, segments))
        self.device_ids = torch.tensor(self.ids, device=dev, dtype=torch.int32)
        self.a = torch.tensor([index[a] for a, b in pairs], device=dev, dtype=torch.long)
        self.b = torch.tensor([index[b] for a, b in pairs], device=dev, dtype=torch.long)
        self.ref = torch.tensor(refs, device=dev, dtype=dtype)
        self.count = torch.tensor(counts, device=dev, dtype=dtype)
        self.weight = torch.tensor(weights, device=dev, dtype=dtype)
        self.pair_count = self.weight.new_tensor(len(self.a))
        self.weight_sum = self.weight.sum()
        self.valid = (self.ref / self.count).abs() > self.threshold
        self.ref_sign = self.ref.sign()
        self.valid_count = self.valid.sum()
        self.batch = None

    def loss(self, geometry, parameters, pending):
        if not self.ids:
            pending['iso_count'] = torch.zeros((), device=self.store.device, dtype=torch.long)
            return torch.zeros((), device=self.store.device, dtype=self.store.dtype)
        if geometry is not None:
            out = geometry.forward(self.device_ids, virial=False, parameters=parameters, energy_only=True)
            energy = out['E_relative'] if not self.pairwise_energy else None
        else:
            if self.batch is None:
                self.batch = self.store.collate(self.ids)
            batch = self.batch
            out = self.model.compute_properties_qnep(
                batch, batch['ktab'], batch['ktab_off'], batch['batch_kidx'], batch['batch_koff'],
                need_forces=False, need_virial=False, backend=self.backend, relative_energy=True)
            energy = out['Etot'] if not self.pairwise_energy else None
        if self.pairwise_energy:
            fa, fb, aa, ab, ia, ib, segments = self.atom_indices
            atom = out['Ei_relative'] if geometry is not None else out['Ei'].reshape(-1)
            diff = atom[fa, aa] - atom[fb, ab] if geometry is not None else atom[ia] - atom[ib]
            delta = self.ref.new_zeros(self.ref.shape).index_add(0, segments, diff)
            delta = delta + (out['E_elec'][self.a] - out['E_elec'][self.b])
        else:
            delta = energy[self.a] - energy[self.b]
        error = (delta - self.ref) / self.count
        mse = (self.weight * error.square()).sum() / self.weight_sum
        loss = self.e0**2 * mse / self.d0**2
        correct = (delta.sign() == self.ref_sign) & self.valid
        pending.update(iso_count=self.pair_count, iso_loss=loss.detach(), iso_rmse=mse.detach().sqrt(),
                       iso_bias=((self.weight * error).sum() / self.weight_sum).detach(),
                       iso_sign_accuracy=(correct.sum() / self.valid_count.clamp_min(1)).detach(),
                       iso_sign_count=self.valid_count.detach())
        pending['iso_total_error'] = (delta - self.ref).detach()
        pending['iso_per_nacl_error'] = error.detach()
        return loss
