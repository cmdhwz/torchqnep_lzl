from copy import copy

import numpy as np
import pytest
import torch

from test_ion_loss import make_case
from torchnep_qnep import parse_qnep_in
from torchnep_qnep.data import QNEPDataStore, read_qnep_xyz, training_structures
from torchnep_qnep.ion_loss import IonLoss, resolve_weights
from torchnep_qnep.model import QNEPModel


def test_ii_only_same_species_and_logging(tmp_path):
    atoms = [('Na', 0, 0, 0), ('Na', 2, 0, 0), ('Na', 9, 0, 0),
             ('Cl', 0, 2, 0), ('Cl', 0, 9, 0), ('O', 1, 0, 0), ('H', 10, 0, 0)]
    h = .02
    header = ('7\nLattice="22 0 0 0 22 0 0 0 22" '
              'Properties=species:S:1:pos:R:3:forces:R:3 energy=0 pbc="T T T"\n')
    blocks = []
    for sign in (0, 1, -1):
        blocks.append(header + ''.join(
            f'{s} {x + (sign*h if i == 0 else 0)} {y} {z} {sign*h} 0 0\n'
            for i, (s, x, y, z) in enumerate(atoms)))
    (tmp_path / 'pairs.xyz').write_text(''.join(blocks))
    groups = ('Na-Na', 'Na-Cl', 'Cl-Na', 'Cl-Cl')
    response = dict(file='pairs.xyz', f0=.1, lr_verified=True,
                    k_min={r: {g: .01 for g in groups} for r in ('sr', 'lr')},
                    pairs=[dict(parent=0, plus=1, minus=2, ion=0, h=h, direction=[1, 0, 0])])
    config = dict(effective_weights={'sr_ii': 1, 'lr_ii': 1}, response=response)
    obj, _, _ = make_case(tmp_path, '22 0 0 0 22 0 0 0 22', atoms, config)
    mask = obj.pools['Na'][0][2].numpy()
    assert mask[0, 8] == 0
    assert mask[1, 8] == 1 and mask[2, 12] == 1
    assert obj.calibration['counts'][8] == obj.calibration['counts'][12] == 1
    assert np.isfinite(obj.calibration['scale']).all()
    logged = dict(config, effective_weights={'sr_ii': 1}, log_only=['lr_ii'])
    logs, logs_store, logs_model = make_case(tmp_path, '22 0 0 0 22 0 0 0 22', atoms, logged)
    disabled = dict(config, effective_weights={'sr_ii': 1})
    off, off_store, off_model = make_case(tmp_path, '22 0 0 0 22 0 0 0 22', atoms, disabled)
    assert logs.weights['lr_ii'] == off.weights['lr_ii'] == 0
    assert logs.calibration['counts'][12] == 1
    assert off.calibration['counts'][12] == 0
    off_model.load_state_dict(logs_model.state_dict())
    results = []
    for loss, store, model in ((logs, logs_store, logs_model), (off, off_store, off_model)):
        forces = torch.ones((len(atoms), 3), dtype=torch.float64, requires_grad=True)
        value = loss.loss(np.array([0]), store.collate([0]), {'forces': forces}, 1.)
        params = (forces,) + tuple(p for p in model.parameters() if p.requires_grad)
        grads = torch.autograd.grad(value, params, allow_unused=True)
        results.append((value, grads))
    torch.testing.assert_close(results[0][0], results[1][0])
    for x, y in zip(results[0][1], results[1][1]):
        assert (x is None) == (y is None)
        if x is not None:
            torch.testing.assert_close(x, y)


def test_resolve_weights_overrides_and_ratios():
    weights = resolve_weights(dict(alpha_sr=2., alpha_lr=3., beta_ii=.4, gamma_ii=.2,
                                   effective_weights={'sr_oh': 0., 'lr_ii': 0.}))
    assert weights['sr'] == 0 and weights['lr_ii'] == 0
    assert weights['sr_ii'] == pytest.approx(.8)
    assert weights['lr'] == 3.


def test_ii_calibration_balances_pairs(tmp_path):
    atoms = [('Na', 0, 0, 0), ('Na', 2, 0, 0), ('Na', 9, 0, 0)]
    lattice = '22 0 0 0 22 0 0 0 22'
    h = .02
    header = ('3\nLattice="22 0 0 0 22 0 0 0 22" '
              'Properties=species:S:1:pos:R:3:forces:R:3 energy=0 pbc="T T T"\n')
    frames = []
    for second_near, k in ((False, 1.), (True, 3.)):
        for sign in (0, 1, -1):
            frames.append(header + ''.join(
                f'{s} {x + (sign*h if i == 0 else 0) if i != 2 or not second_near else 3} {y} {z} '
                f'{sign*h*k if i else 0} 0 0\n'
                for i, (s, x, y, z) in enumerate(atoms)))
    (tmp_path / 'pairs.xyz').write_text(''.join(frames))
    response = dict(file='pairs.xyz', f0=1., k_min={'sr': {'Na-Na': .01}},
                    pairs=[dict(parent=i, plus=i+1, minus=i+2, ion=0, h=h, direction=[1, 0, 0])
                           for i in (0, 3)])
    obj, _, _ = make_case(tmp_path, lattice, atoms,
                          dict(weights=dict(ion=0, shell=0, sr=0, lr=0),
                               effective_weights={'sr_ii': 1}, response=response))
    masks = [p[2].numpy() for p in obj.pools['Na']]
    assert all(mask[0, 8] == 0 for mask in masks)
    assert masks[0][:, 8].sum() == pytest.approx(1)
    assert masks[1][:, 8].sum() == pytest.approx(1)
    assert obj.calibration['counts'][8] == 2
    assert 1 / obj.calibration['scale'][8] == pytest.approx((1 + 9) / 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize("mode,weighted", [(2, False), (3, False), (2, True), (3, True)])
def test_all_channels_graph_and_energy_only(tmp_path, mode, weighted):
    atoms = [('Na', 0, 0, 0), ('Na', 2, 0, 0), ('Na', 9, 0, 0),
             ('Cl', 0, 2, 0), ('Cl', 0, 9, 0), ('O', 1, 0, 0), ('H', 10, 0, 0)]
    # Keep Na/Cl counts equal for the isocompositional energy pair.
    atoms.append(('Cl', 9, 2, 0))
    lattice = '22 0 0 0 22 0 0 0 22'
    make_case(tmp_path, lattice, atoms)
    header = ('8\nLattice="22 0 0 0 22 0 0 0 22" '
              'Properties=species:S:1:pos:R:3:forces:R:3 energy={energy} pbc="T T T"\n')
    def frame(shift=0., energy=0., sign=0):
        return header.format(energy=energy) + ''.join(
            f'{s} {x + (shift if i == 0 else 0)} {y} {z} {sign*.02*(i+1)} 0 0\n'
            for i, (s, x, y, z) in enumerate(atoms))
    (tmp_path / 'train.xyz').write_text(frame() + frame(.1, 1.))
    (tmp_path / 'pairs.xyz').write_text(frame() + frame(.02, sign=1) + frame(-.02, sign=-1))
    cfg = parse_qnep_in(str(tmp_path / 'nep.in'))
    cfg['charge_mode'] = mode
    frames = read_qnep_xyz(str(tmp_path / 'train.xyz'))
    device = torch.device('cuda:0')
    store = QNEPDataStore(training_structures(frames, cfg, 'compact'), device, torch.float32, cfg)
    model = QNEPModel(cfg).to(device).float()
    groups = ('Na-O', 'Na-H', 'Cl-O', 'Cl-H', 'Na-Na', 'Na-Cl', 'Cl-Na', 'Cl-Cl')
    config = dict(alpha_ion=.2, alpha_shell=.3, alpha_sr=.4, alpha_lr=.5,
                  beta_ii=.6, gamma_ii=.7, alpha_iso=.8,
                  shells={k: [1.5, 2.5] for k in groups[:4]},
                  iso=dict(e0=1., d0=1., pairs=[dict(a=0, b=1)]),
                  response=dict(file='pairs.xyz', f0=.1, lr_verified=True,
                                k_min={r: {g: .01 for g in groups} for r in ('sr', 'lr')},
                                pairs=[dict(parent=0, plus=1, minus=2, ion=0, h=.02,
                                            direction=[1, 0, 0])]))
    if weighted:
        config.update(sr_group_weights={'Na-O': .7, 'Na-Na': .25, 'Na-Cl': 1.5},
                      lr_group_weights={'Na-H': 2., 'Na-Na': 0., 'Na-Cl': .3})
    obj = IonLoss(tmp_path / 'ion.json', config, frames, cfg, model, store, 'auto', 'compact',
                  use_cuda=True, batch_size=2)
    assert obj.graph_ready
    ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
    out = obj.native_geometry.forward(ids, virial=False)
    energy = obj.native_geometry.forward(ids, virial=False, energy_only=True)['Etot']
    torch.testing.assert_close(energy, out['Etot'], rtol=2e-4, atol=1e-5)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    energy_grad = torch.autograd.grad(energy.sum(), params, allow_unused=True, retain_graph=True)
    normal_grad = torch.autograd.grad(out['Etot'].sum(), params, allow_unused=True, retain_graph=True)
    for x, y in zip(energy_grad, normal_grad):
        assert (x is None) == (y is None)
        if x is not None:
            torch.testing.assert_close(x, y, rtol=3e-3, atol=2e-5)


    batch = store.collate([0, 1])
    regular = obj.loss(np.array([0, 1]), batch, {'forces': out['forces'].reshape(-1, 3)}, 1.)
    graph = obj.graph_loss(ids, torch.ones(2, device=device), out, {}, 1.)
    torch.testing.assert_close(graph, regular, rtol=3e-4, atol=1e-5)
    a = torch.autograd.grad(regular, params, allow_unused=True, retain_graph=True)
    b = torch.autograd.grad(graph, params, allow_unused=True)
    for x, y in zip(a, b):
        assert (x is None) == (y is None)
        if x is not None:
            torch.testing.assert_close(x, y, rtol=3e-3, atol=2e-5)

    from torchnep_qnep.fast import StepGraph, objective
    del out, energy, energy_grad, normal_grad, regular, graph, a, b
    cache = obj.native_geometry
    weights = dict(lambda_e=.37, lambda_f=.4, lambda_v=0., lambda_q=0.)
    tw = torch.tensor([1., 2., 3., 4.], device=device)
    optim = torch.optim.AdamW(params, lr=0., fused=True)
    graph = StepGraph(cache, 2, weights, tw, 0., optim=optim, ion=obj)
    assert graph.packed is not None
    active = torch.ones(2, device=device)
    loss, _ = objective(cache, ids, active, weights, tw, ion=obj)
    expected = torch.autograd.grad(loss, params, allow_unused=True)
    expected = [None if g is None else g.detach().clone() for g in expected]
    del loss
    _, bad = graph.epoch([np.array([0, 1])], optim)
    assert not bad
    for p, grad in zip(params, expected):
        if grad is not None:
            torch.testing.assert_close(p.grad, grad, rtol=3e-3, atol=2e-5)
    obj.epoch_metrics()
    assert obj.step == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('mode', [0, 2])
def test_packed_ion_smaller_response(mode, tmp_path):
    pytest.importorskip('cuda.bindings.nvrtc')
    from torchnep_qnep.fast import StepGraph, objective

    atoms = [('Na', 0, 0, 0), ('Na', 2, 0, 0), ('Na', 9, 0, 0),
             ('Cl', 0, 2, 0), ('Cl', 0, 9, 0), ('O', 1, 0, 0), ('H', 10, 0, 0)]
    lattice = '22 0 0 0 22 0 0 0 22'
    make_case(tmp_path, lattice, atoms)

    def frame(items, shift=0., sign=0):
        header = (f'{len(items)}\nLattice="{lattice}" '
                  'Properties=species:S:1:pos:R:3:forces:R:3 energy=0 pbc="T T T"\n')
        return header + ''.join(
            f'{s} {x + (shift if i == 0 else 0)} {y} {z} {sign*.02*(i+1)} 0 0\n'
            for i, (s, x, y, z) in enumerate(items))

    static = atoms + [('Cl', 9, 2, 0)]
    (tmp_path / 'train.xyz').write_text(frame(static) + frame(static, .1))
    (tmp_path / 'pairs.xyz').write_text(frame(atoms) + frame(atoms, .02, 1) + frame(atoms, -.02, -1))
    cfg = parse_qnep_in(str(tmp_path / 'nep.in'))
    cfg['charge_mode'] = mode
    frames = read_qnep_xyz(str(tmp_path / 'train.xyz'))
    device = torch.device('cuda:0')
    store = QNEPDataStore(training_structures(frames, cfg, 'compact'), device, torch.float32, cfg)
    model = QNEPModel(cfg).to(device).float()
    groups = ('Na-O', 'Na-H', 'Cl-O', 'Cl-H', 'Na-Na', 'Na-Cl', 'Cl-Na', 'Cl-Cl')
    config = dict(alpha_ion=.2, alpha_shell=.3, alpha_sr=.4, alpha_lr=.5,
                  beta_ii=.6, gamma_ii=.7, shells={k: [1.5, 2.5] for k in groups[:4]},
                  response=dict(file='pairs.xyz', f0=.1, lr_verified=True,
                                k_min={r: {g: .01 for g in groups} for r in ('sr', 'lr')},
                                pairs=[dict(parent=0, plus=1, minus=2, ion=0, h=.02,
                                            direction=[1, 0, 0])]))
    obj = IonLoss(tmp_path / 'ion.json', config, frames, cfg, model, store, 'auto', 'compact',
                  use_cuda=True, batch_size=2)
    cache = obj.native_geometry
    assert obj.joint_offset == len(frames)
    weights = dict(lambda_e=1., lambda_f=.4, lambda_v=0., lambda_q=0.)
    tw = torch.tensor([1., 2., 3., 4.], device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=0., fused=True)
    with pytest.raises(ValueError, match="native geometry"):
        StepGraph(copy(cache), 2, weights, tw, 0., optim=optim, ion=obj)
    graph = StepGraph(cache, 2, weights, tw, 0., optim=optim, ion=obj)
    assert graph.packed is not None
    for order in ([0, 1], [1]):
        ids = torch.tensor(order, device=device, dtype=torch.int32)
        active = torch.ones_like(ids, dtype=torch.float32)
        loss, _ = objective(cache, ids, active, weights, tw, ion=obj)
        expected = torch.autograd.grad(loss, params, allow_unused=True)
        expected = [None if g is None else g.detach().clone() for g in expected]
        del loss
        _, bad = graph.epoch([np.asarray(order)], optim)
        assert not bad
        for p, grad in zip(params, expected):
            if grad is not None:
                torch.testing.assert_close(p.grad, grad, rtol=3e-3, atol=2e-5)
        obj.epoch_metrics()
    assert obj.step == 2
