"""Differentiable directed physical losses; energies are total eV."""
import torch


def _fc_layout(shells, device):
    atoms = [atom for shell in shells for atom in shell['atoms']]
    shell_ids = [i for i, shell in enumerate(shells) for _ in shell['atoms']]
    indices = torch.tensor(atoms, dtype=torch.long, device=device)
    ids = torch.tensor(shell_ids, dtype=torch.long, device=device)
    membership = (torch.arange(len(shells), device=device)[:, None] == ids).double()
    counts = membership.sum(dim=1)
    weights = torch.tensor([shell['weight'] for shell in shells], dtype=torch.float64, device=device)
    return indices, membership, counts, weights


def _e(e, i):
    return e[('train', i)].double()


def _compute_term(term, groups, energies, forces, ref_e, ref_f, scales):
    # Public single-term calls share the exact same calculations as training.
    return DirectedLoss._evaluate_impl(groups, energies, forces, ref_e, ref_f, scales, [], diagnostics=False)[0][term]


def compute_d3_loss(g, pred, ref, scales):
    return _compute_term('d3', {'d3': g}, pred, {}, ref, {}, scales)


def compute_axial_loss(g, pred, ref, scales):
    return _compute_term('axial', {'axial': g}, pred[0], pred[1], ref[0], ref[1], scales)


def compute_collective_loss(g, pred, ref, scales):
    return _compute_term('collective', {'collective': g}, pred[0], pred[1], ref[0], ref[1], scales)


def compute_fc_loss(g, pred, ref, scales):
    return _compute_term('fc', {'fc': g}, {}, pred, {}, ref, scales)


def compute_angular_extra_loss(groups, pred, ref, scales):
    if not any(groups.get(k) for k in ('ring_E', 'ring_F', 'gz')):
        raise ValueError('No angular subterms available')
    return _compute_term('angular', {k: v for k, v in groups.items() if v}, pred[0], pred[1], ref[0], ref[1], scales)


def compute_ti_thermal_loss(g, pred, ref, scales):
    return _compute_term('thermal', {'thermal': g}, {}, pred, {}, ref, scales)


class DirectedLoss:
    """Fixed, reproducible directed constraints over the original train store."""
    terms = ('d3', 'axial', 'collective', 'fc', 'angular', 'thermal')
    refs_by_kind = {'d3': ('plus', 'minus'), 'axial': ('center', 'state'),
                    'collective': ('center', 'chain', 'all'), 'fc': ('first', 'second'),
                    'ring_E': ('state', 'ref'), 'ring_F': ('state',),
                    'gz': ('com60', 'free60', 'com150', 'free150'), 'thermal': ('state',)}
    force_refs_by_kind = {'axial': ('state',), 'collective': ('chain', 'all'),
                          'fc': ('first', 'second'), 'ring_F': ('state',),
                          'thermal': ('state',)}

    def __init__(self, config_path, pes, total_steps, *, calibrating=False):
        import json
        import math
        from pathlib import Path
        path = Path(config_path).resolve()
        self.config = json.loads(path.read_text(encoding='utf-8'))
        self.pes, self.total_steps = pes, int(total_steps)
        if self.total_steps <= 0:
            raise ValueError('total_steps must be positive')
        self.seed = int(self.config['seed'])
        self.scales = self.config['scales']
        for k in ('sigma_D','sigma_axial_E','sigma_axial_F','sigma_collective_E',
                  'sigma_collective_F','sigma_angular_E','sigma_angular_F','sigma_Gz',
                  'sigma_T','FC_shell_floor','FC_atom_floor'):
            if not math.isfinite(float(self.scales[k])) or float(self.scales[k]) <= 0:
                raise ValueError('Invalid scale ' + k)
        manifest_path = (path.parent / self.config['manifest']).resolve()
        raw = manifest_path.read_bytes()
        self.manifest = json.loads(raw)
        cal_path = (path.parent / self.config['calibration']).resolve()
        if calibrating:
            self.lambdas = dict.fromkeys(self.terms, 1.0)
            self.calibration = None
        else:
            cal_raw = cal_path.read_bytes()
            self.calibration = json.loads(cal_raw)
            raw_lambdas = self.calibration['lambdas']
            self.stage_lambdas = (raw_lambdas if 'stage1' in raw_lambdas else
                                  {'stage1': raw_lambdas, 'stage2': raw_lambdas})
            if set(self.stage_lambdas) != {'stage1', 'stage2'}:
                raise ValueError('Directed lambdas require stage1 and stage2')
            if any(not math.isfinite(float(v[k])) or float(v[k]) < 0 for v in self.stage_lambdas.values() for k in self.terms):
                raise ValueError('Invalid directed lambdas')
            self.lambdas = {k: max(float(v[k]) for v in self.stage_lambdas.values()) for k in self.terms}
            if self.calibration.get('status') != 'ready' and any(float(self.lambdas[k]) != 0 for k in self.terms):
                raise ValueError('Directed calibration is not ready')
            if any(not math.isfinite(float(self.lambdas[k])) or float(self.lambdas[k]) < 0 for k in self.terms):
                raise ValueError('Invalid directed lambdas')
        import copy
        self.groups = copy.deepcopy(self.manifest['groups'])
        self.partial = [k for k in ('ring_E', 'ring_F', 'gz') if not self.groups.get(k)]
        if not calibrating and self.lambdas['angular'] and self.partial:
            raise ValueError('Missing angular subterms: ' + ', '.join(self.partial))
        ids = self.manifest['frame_ids']
        if len(ids['train']) != pes.stores['train'].n:
            raise ValueError('Manifest train frame count mismatch')
        if set(ids['train']) & set(ids['valid']):
            raise ValueError('Train/valid case IDs overlap')
        all_ids = []
        self.reference_e, self.reference_f = {}, {}
        store = pes.stores['train']
        device = pes.model.q_scaler.device
        for kind, keys in self.refs_by_kind.items():
            for group in self.groups.get(kind, []):
                all_ids.append(group['id'])
                for key in keys:
                    i = group[key]
                    if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < store.n:
                        raise ValueError('Invalid train frame reference')
                    meta = self.manifest['frames'].get(str(i))
                    if meta is None or meta['case_id'] != ids['train'][i]:
                        raise ValueError('Manifest frame identity mismatch')
                    energy_needed = kind in ('d3', 'axial', 'collective', 'ring_E', 'gz')
                    force_needed = key in self.force_refs_by_kind.get(kind, ())
                    if energy_needed:
                        if not store.has_energy_flag[i]:
                            raise ValueError('Missing directed energy label')
                        self.reference_e['train',i] = torch.as_tensor(store.energy[i], dtype=torch.float64, device=device)
                    if force_needed:
                        if not store.has_forces_flag[i]:
                            raise ValueError('Missing directed force label')
                        self.reference_f['train',i] = torch.as_tensor(store.forces[i], dtype=torch.float64, device=device)
        if len(set(all_ids)) != len(all_ids):
            raise ValueError('Duplicate directed group id')
        self.pools = {}
        for kind, groups in self.groups.items():
            if kind not in self.refs_by_kind:
                continue
            pools = {}
            for group in groups:
                bucket = (group.get('pressure_GPa'), group.get('mode') if kind == 'axial' else None)
                pools.setdefault(bucket, []).append(group)
                for key in ('atoms', 'chain_atoms', 'all_atoms'):
                    if key in group:
                        frame = group.get('state', group.get('chain' if key == 'chain_atoms' else 'all', group.get('first', group.get('plus'))))
                        atoms = group[key]
                        if not atoms or len(set(atoms)) != len(atoms) or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= store.natoms[frame] for i in atoms):
                            raise ValueError('Invalid atom indices')
                if kind == 'fc':
                    if not math.isfinite(float(group['dq'])) or not group['dq']:
                        raise ValueError('Invalid FC dq')
                    atoms = [i for shell in group['shells'] for i in shell['atoms']]
                    if not atoms or len(set(atoms)) != len(atoms) or any(i < 0 or i >= store.natoms[group['first']] for i in atoms):
                        raise ValueError('Invalid FC shell indices')
                    if any(not shell['atoms'] or shell['weight'] <= 0 for shell in group['shells']):
                        raise ValueError('Invalid FC shell')
                for key in ('axis', 'directions', 'radial'):
                    if key in group:
                        group[key] = torch.as_tensor(group[key], dtype=torch.float64, device=device)
                group['_indices'] = {key: torch.as_tensor(group[key], dtype=torch.long, device=device)
                                     for key in ('atoms', 'chain_atoms', 'all_atoms') if key in group}
                if kind == 'fc':
                    ref_delta = (self.reference_f['train', group['second']] -
                                 self.reference_f['train', group['first']])
                    group['_fc_layout'] = _fc_layout(group['shells'], device)
                    idx, membership, counts, _ = group['_fc_layout']
                    phi = -(ref_delta.index_select(0, idx) * group['axis']).sum(-1) / group['dq']
                    group['_fc_ref'] = (phi, (membership @ phi).abs().clamp_min(self.scales['FC_shell_floor']),
                                        (membership @ phi.square() / counts).sqrt().clamp_min(self.scales['FC_atom_floor']))
                if kind == 'thermal':
                    valid = [i for i, present in enumerate(group['mask']) if present]
                    group['_valid_indices'] = torch.as_tensor(valid, dtype=torch.long, device=device)
                    group['_valid_count'] = len(valid)
                    group['_valid_count_tensor'] = torch.tensor(len(valid), dtype=torch.float64, device=device)
                    group['_valid_radial'] = group['radial'].index_select(0, group['_valid_indices'])
                    group['_valid_tangent'] = torch.linalg.cross(group['axis'].expand_as(group['_valid_radial']), group['_valid_radial'])
            self.pools[kind] = pools
        for term in self.terms:
            kinds = ('ring_E','ring_F','gz') if term == 'angular' else (term,)
            if self.lambdas[term] and not any(self.groups.get(k) for k in kinds):
                raise ValueError('No groups for directed term ' + term)
        base = self.config['base_coefficients']
        self.stage_coefficients = (base if 'stage1' in base else {'stage1': base, 'stage2': base})
        if set(self.stage_coefficients) != {'stage1', 'stage2'}:
            raise ValueError('PES coefficients require stage1 and stage2')
        for values in self.stage_coefficients.values():
            if set(values) != {'ang', 'coop', 'proj'} or any(
                    not math.isfinite(float(v)) or float(v) < 0 for v in values.values()):
                raise ValueError('Invalid PES coefficients')
        if calibrating:
            self.stage_lambdas = {'stage1': self.lambdas, 'stage2': self.lambdas}
        self.set_stage(False)

    def set_stage(self, in_stage2):
        stage = 'stage2' if in_stage2 else 'stage1'
        self.lambdas = self.stage_lambdas[stage]
        self.base_coefficients = self.stage_coefficients[stage]

    def state_dict(self):
        return {'manifest': self.manifest, 'config': self.config, 'calibration': self.calibration,
                'total_steps': self.total_steps, 'seed': self.seed}

    def load_state_dict(self, state):
        if state != self.state_dict():
            raise ValueError('Directed configuration or schedule changed on resume')

    def select(self, step):
        import random
        rng = random.Random(self.seed + int(step))
        selected, refs = {}, []
        for kind, keys in self.refs_by_kind.items():
            term = 'angular' if kind in ('ring_E','ring_F','gz') else kind
            groups = self.groups.get(kind, []) if self.lambdas[term] else []
            if not groups:
                continue
            pools = self.pools[kind]
            bucket = rng.choice(list(pools))
            group = rng.choice(pools[bucket])
            selected[kind] = group
            refs.extend(('train', group[k]) for k in keys)
        return selected, list(dict.fromkeys(refs))

    def prediction_plan(self, selected, refs):
        """Partition ordered train references, computing forces only where needed."""
        force = {g[key] for kind, g in selected.items()
                 for key in self.force_refs_by_kind.get(kind, ())}
        indices = []
        seen = set()
        for split, idx in refs:
            if split != 'train':
                raise ValueError('Directed predictions require training frames')
            if idx not in seen:
                indices.append(idx)
                seen.add(idx)
        if not force <= seen:
            raise ValueError('Missing directed force reference')
        need_force = [i for i in indices if i in force]
        energy_only = [i for i in indices if i not in force]
        return [(group, flag) for group, flag in ((need_force, True), (energy_only, False)) if group]

    def predict(self, plan, batches=None):
        """Predict a plan using collated batches, or collate each group on demand."""
        energies, forces = {}, {}
        if batches is None:
            batches = (self.pes.stores['train'].collate(indices) for indices, _ in plan)
        iterator = iter(batches)
        for indices, need_force in plan:
            batch = next(iterator)
            e, f = self.pes._predict_batch('train', indices, batch, need_force)
            energies.update(e)
            forces.update(f)
        return energies, forces

    def evaluate(self, selected, energies, forces):
        return self._evaluate_impl(selected, energies, forces, self.reference_e, self.reference_f, self.scales, self.partial)

    @staticmethod
    def _evaluate_impl(selected, energies, forces, ref_e, ref_f, scales, partial, diagnostics=True):
        losses, metrics, angular = {}, {}, []

        def add(kind, name, value):
            if diagnostics:
                g = selected[kind]
                metrics[f"{kind}|{g.get('pressure_GPa')}|{g['id']}|{name}"] = value.detach().double()

        def indices(g, key, device):
            cached = g.get('_indices', {}).get(key)
            return cached if cached is not None else torch.as_tensor(g[key], dtype=torch.long, device=device)

        def energy_error(i, j, n):
            return (1000 * (_e(energies, i) - _e(energies, j)) / n -
                    1000 * (_e(ref_e, i) - _e(ref_e, j)) / n)

        def force_error(g, frame, atom_key, direction):
            p, r = forces['train', frame].double(), ref_f['train', frame].double()
            idx = indices(g, atom_key, p.device)
            direction = torch.as_tensor(direction, dtype=p.dtype, device=p.device)
            return ((p.index_select(0, idx) - r.index_select(0, idx)) * direction).sum(-1).mean()

        if 'd3' in selected:
            g = selected['d3']; de = energy_error(g['plus'], g['minus'], g['n'])
            losses['d3'] = (de / scales['sigma_D']).square()
            add('d3', 'energy_meV_per_Ti', de)
        if 'axial' in selected:
            g = selected['axial']; de = energy_error(g['state'], g['center'], g['n'])
            df = force_error(g, g['state'], 'atoms', g['axis'])
            le = (de / scales['sigma_axial_E']).square(); lf = (df / scales['sigma_axial_F']).square()
            losses['axial'] = (le + lf) / 2
            add('axial', 'energy_meV_per_Ti', de); add('axial', 'force_eV_per_A', df)
            add('axial', 'energy_loss', le); add('axial', 'force_loss', lf)
        if 'collective' in selected:
            g = selected['collective']
            de = energy_error(g['all'], g['center'], len(g['all_atoms'])) - energy_error(g['chain'], g['center'], len(g['chain_atoms']))
            df = force_error(g, g['all'], 'all_atoms', g['axis']) - force_error(g, g['chain'], 'chain_atoms', g['axis'])
            le = (de / scales['sigma_collective_E']).square(); lf = (df / scales['sigma_collective_F']).square()
            losses['collective'] = (le + lf) / 2
            add('collective', 'energy_meV_per_Ti', de); add('collective', 'force_eV_per_A', df)
            add('collective', 'energy_loss', le); add('collective', 'force_loss', lf)
        if 'fc' in selected:
            g = selected['fc']
            pred_diff = forces['train', g['second']].double() - forces['train', g['first']].double()
            axis = torch.as_tensor(g['axis'], dtype=pred_diff.dtype, device=pred_diff.device)
            layout = g.get('_fc_layout')
            if layout is None:
                layout = _fc_layout(g['shells'], pred_diff.device)
            idx, membership, counts, weights = layout
            pp = -(pred_diff.index_select(0, idx) * axis).sum(-1) / g['dq']
            cached_ref = g.get('_fc_ref') if diagnostics else None
            if cached_ref is None:
                ref_diff = ref_f['train', g['second']].double() - ref_f['train', g['first']].double()
                rp = -(ref_diff.index_select(0, idx) * axis).sum(-1) / g['dq']
                shell_scale = (membership @ rp).abs().clamp_min(scales['FC_shell_floor'])
                atom_scale = (membership @ rp.square() / counts).sqrt().clamp_min(scales['FC_atom_floor'])
            else:
                rp, shell_scale, atom_scale = cached_ref
            delta = pp - rp
            shell_delta = membership @ delta
            atom_mse = membership @ delta.square() / counts
            le = (shell_delta / shell_scale).square()
            lf = atom_mse / atom_scale.square()
            losses['fc'] = (weights * (le + lf)).sum() / (2 * weights.sum())
            if diagnostics:
                for sh, sd, am, se, ae in zip(g['shells'], shell_delta.unbind(), atom_mse.unbind(), le.unbind(), lf.unbind()):
                    add('fc', sh['name'] + '_shell_eV_per_A2', sd)
                    add('fc', sh['name'] + '_atom_mse_eV2_per_A4', am)
                    add('fc', sh['name'] + '_shell_loss', se); add('fc', sh['name'] + '_atom_loss', ae)
        if 'ring_E' in selected:
            g = selected['ring_E']; de = energy_error(g['state'], g['ref'], g['n'])
            value = (de / scales['sigma_angular_E']).square(); angular.append(value)
            add('ring_E', 'energy_meV_per_Ti', de); add('ring_E', 'loss', value)
        if 'ring_F' in selected:
            g = selected['ring_F']; df = force_error(g, g['state'], 'atoms', g['directions'])
            value = (df / scales['sigma_angular_F']).square(); angular.append(value)
            add('ring_F', 'force_eV_per_A', df); add('ring_F', 'loss', value)
        if 'gz' in selected:
            g = selected['gz']; a = energy_error(g['com60'], g['free60'], g['n']); b = energy_error(g['com150'], g['free150'], g['n'])
            value = ((a / scales['sigma_Gz']).square() / 2 + (b / scales['sigma_Gz']).square() / 2 + ((a-b) / scales['sigma_Gz']).square()) / 2
            angular.append(value)
            add('gz', 'G60_meV_per_Ti', a); add('gz', 'G150_meV_per_Ti', b); add('gz', 'delta_meV_per_Ti', a-b); add('gz', 'loss', value)
        if angular: losses['angular'] = sum(angular) / len(angular)
        if 'thermal' in selected:
            g = selected['thermal']; pred = forces['train', g['state']].double(); ref = ref_f['train', g['state']].double()
            idx = indices(g, 'atoms', pred.device); d = pred.index_select(0, idx) - ref.index_select(0, idx)
            axis = torch.as_tensor(g['axis'], dtype=d.dtype, device=d.device); z = (d * axis).sum(-1)
            losses['thermal'] = (d.square().sum(-1) + z.square()).mean() / (4 * scales['sigma_T']**2)
            if not diagnostics:
                return losses, {}
            d, z = d.detach(), z.detach()
            perp = d - z[:, None] * axis
            add('thermal', 'axial_mse_eV2_per_A2', z.square().mean()); add('thermal', 'perp_mse_eV2_per_A2', perp.square().sum(-1).mean())
            valid = g.get('_valid_count')
            if valid is None:
                valid_idx = torch.as_tensor([i for i, present in enumerate(g['mask']) if present], dtype=torch.long, device=d.device)
                valid = len([present for present in g['mask'] if present])
                radial = torch.as_tensor(g['radial'], dtype=d.dtype, device=d.device).index_select(0, valid_idx)
                tangent = torch.linalg.cross(axis.expand_as(radial), radial)
            else:
                valid_idx = g['_valid_indices']; radial = g['_valid_radial']; tangent = g['_valid_tangent']
            if valid:
                dv = d.index_select(0, valid_idx)
                add('thermal', 'radial_mse_eV2_per_A2', (dv * radial).sum(-1).square().mean())
                add('thermal', 'tangent_mse_eV2_per_A2', (dv * tangent).sum(-1).square().mean())
            count_tensor = g.get('_valid_count_tensor')
            add('thermal', 'radial_valid_count', count_tensor if count_tensor is not None else d.new_tensor(valid))
        info = {'groups': {k: g['id'] for k, g in selected.items()}, 'missing_angular': partial, 'metrics': metrics} if diagnostics else {}
        return losses, info
