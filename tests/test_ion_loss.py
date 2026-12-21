import numpy as np
import pytest
import torch

from torchnep_qnep import parse_qnep_in
from torchnep_qnep.data import QNEPDataStore, read_qnep_xyz, training_structures
from torchnep_qnep.ion_loss import IonLoss
from torchnep_qnep.model import QNEPModel


def make_case(tmp_path, lattice, atoms, config=None):
    inp = tmp_path / 'nep.in'
    inp.write_text('type 4 Na Cl O H\nmodel nep\ncutoff 3 3\nn_max 1 1\nbasis_size 2 2\nl_max 4 0 0\nneuron 4\n')
    cfg = parse_qnep_in(str(inp))
    xyz = tmp_path / 'train.xyz'
    xyz.write_text(f'{len(atoms)}\nLattice="{lattice}" Properties=species:S:1:pos:R:3:forces:R:3 energy=0 pbc="T T T"\n' +
                   ''.join(f'{s} {x} {y} {z} 0 0 0\n' for s, x, y, z in atoms))
    frames = read_qnep_xyz(str(xyz))
    store = QNEPDataStore(training_structures(frames, cfg, 'compact'), torch.device('cpu'), torch.float64, cfg)
    model = QNEPModel(cfg).double()
    settings = dict(enabled=True, weights=dict(ion=1, shell=1, sr=0, lr=0),
                    shells={k: [1.5, 2.5] for k in ('Na-O', 'Na-H', 'Cl-O', 'Cl-H')})
    if config:
        settings.update(config)
    obj = IonLoss(tmp_path / 'ion.json', settings, frames, cfg, model, store, 'auto', 'compact')
    return obj, store, model


def test_graph_static_tail_and_success(tmp_path):
    from types import SimpleNamespace

    atoms = [('Na', 0, 0, 0), ('O', 1, 0, 0)]
    loss, store, _ = make_case(tmp_path, '10 0 0 0 10 0 0 0 10', atoms)
    loss.graph_ready = True
    loss.graph_step = torch.tensor(0)
    loss.graph_n = torch.tensor(0., dtype=loss.dtype)
    loss.graph_records = {}
    loss.graph_pools = []
    loss.graph_masks = loss.masks.reshape(1, 2, 10).to(loss.dtype)
    loss.native_geometry = SimpleNamespace(targets={'forces': torch.zeros(1, 2, 3, dtype=loss.dtype)})
    force = torch.tensor([[[3., 0, 0], [0, 3., 0]], [[30., 0, 0], [0, 30., 0]]], dtype=loss.dtype)
    actual = loss.graph_loss(torch.tensor([0, 0]), torch.tensor([1, 0]), {'forces': force}, {}, 1.)
    expected = loss.loss(np.array([0]), store.collate([0]), {'forces': force[0]}, 1.)
    torch.testing.assert_close(actual, expected)
    loss.graph_success(torch.tensor(False))
    assert loss.graph_step.item() == 0
    loss.graph_success(torch.tensor(True))
    metrics = loss.epoch_metrics()
    assert loss.step == 1 and metrics['static_counts'][:3] == [1, 0, 1]
    assert loss.graph_n.item() == 0


@pytest.mark.parametrize('lattice, oxygen', [
    ('10 0 0 0 10 0 0 0 10', (9., 0., 0.)),
    ('10 0 0 4 8 0 0 0 10', (3.6, 7.2, 0.)),
])
def test_periodic_shell_and_missing_groups(tmp_path, lattice, oxygen):
    # The O is in shell 1 across a cell boundary; H is in shell 2.
    atoms = [('Na', 0, 0, 0), ('O', *oxygen), ('H', 2, 0, 0)]
    loss, store, _ = make_case(tmp_path, lattice, atoms)
    predicted = torch.tensor([[3., 0, 0], [0, 3., 0], [0, 0, 6.]], dtype=torch.float64, requires_grad=True)
    terms = loss.terms(np.array([0]), store.collate([0]), {'forces': predicted})
    torch.testing.assert_close(terms['ion'], predicted.new_tensor(3.))
    # Na-O and Na-H are equally weighted even though their residuals differ.
    torch.testing.assert_close(terms['shell'], predicted.new_tensor(7.5))
    assert terms['sr'].item() == 0 and terms['lr'].item() == 0
    (terms['ion'] + terms['shell']).backward()
    torch.testing.assert_close(predicted.grad, torch.tensor([[2., 0, 0], [0, 1., 0], [0, 0, 2.]], dtype=torch.float64))


def test_shell_layer_weights_and_overlapping_ions(tmp_path):
    atoms = [('Na', 0, 0, 0), ('Na', .2, 0, 0), ('Cl', 0, 1, 0),
             ('O', 1, 0, 0), ('O', 2, 0, 0)]
    loss, store, _ = make_case(tmp_path, '12 0 0 0 12 0 0 0 12', atoms)
    f = torch.tensor([[0., 0, 0], [0, 0, 0], [0, 0, 0], [3, 0, 0], [6, 0, 0]], dtype=torch.float64)
    terms = loss.terms(np.array([0]), store.collate([0]), {'forces': f})
    # Both Na-O and Cl-O have one atom per shell; same-species ions do not duplicate O.
    torch.testing.assert_close(terms['shell'], f.new_tensor(.7 * 3 + .3 * 12))


def test_response_terms_and_parameter_gradient(tmp_path):
    atoms = [('Na', 0, 0, 0), ('O', 2, 0, 0), ('H', 10, 0, 0)]
    _, store, model = make_case(tmp_path, '30 0 0 0 30 0 0 0 30', atoms)
    cfg = parse_qnep_in(str(tmp_path / 'nep.in'))
    cfg['charge_mode'] = 2
    frames = read_qnep_xyz(str(tmp_path / 'train.xyz'))
    store = QNEPDataStore(training_structures(frames, cfg, 'compact'), torch.device('cpu'), torch.float64, cfg)
    model = QNEPModel(cfg).double()
    direction = np.array([1., 1., 0.]) / np.sqrt(2.)
    h = .02
    header = ('3\nLattice="30 0 0 0 30 0 0 0 30" '
              'Properties=species:S:1:pos:R:3:forces:R:3 energy=0 pbc="T T T"\n')
    blocks = []
    for sign in (0, 1, -1):
        shift = sign * h * direction
        blocks.append(header +
                      f'Na {shift[0]} {shift[1]} 0 0 0 0\n' +
                      f'O 2 0 0 {sign*h} 0 0\n' +
                      f'H 10 0 0 {2*sign*h} 0 0\n')
    (tmp_path / 'pairs.xyz').write_text(''.join(blocks))
    keys = ('Na-O', 'Na-H', 'Cl-O', 'Cl-H')
    settings = dict(enabled=True, weights=dict(ion=0, shell=0, sr=1, lr=1),
                    shells={k: [1.5, 2.5] for k in keys},
                    response=dict(file='pairs.xyz', f0=.1, lr_verified=True,
                                  k_min={x: {k: .01 for k in keys} for x in ('sr', 'lr')},
                                  pairs=[dict(parent=0, plus=1, minus=2, ion=0, h=h,
                                              direction=direction.tolist())]))
    obj = IonLoss(tmp_path / 'ion.json', settings, frames, cfg, model, store, 'auto', 'compact')
    pair_frames = read_qnep_xyz(str(tmp_path / 'pairs.xyz'))
    pair_store = QNEPDataStore(training_structures(pair_frames, cfg, 'compact'), torch.device('cpu'), torch.float64, cfg)
    batch = pair_store.collate([1, 2])
    pred = model.compute_properties_qnep(batch, batch['ktab'], batch['ktab_off'],
            batch['batch_kidx'], batch['batch_koff'], need_forces=True,
            need_virial=False, backend='auto')['forces'].reshape(2, 3, 3)
    k = (pred[0] - pred[1]) / (2*h)
    terms = obj.terms(np.array([0]), store.collate([0]), {'forces': torch.zeros((3, 3), dtype=torch.float64)})
    for name, atom, target in [('sr', 1, 1.), ('lr', 2, 2.)]:
        ref = k.new_tensor([target, 0., 0.])
        expected = .01 * (k[atom] - ref).square().mean() / (target**2 / 3)
        torch.testing.assert_close(terms[name], expected, rtol=1e-6, atol=1e-9)
    param = model.fitting_nets[0].w0
    analytic = torch.autograd.grad(terms['sr'] + terms['lr'], param)[0].flatten()[0].item()
    original = param.flatten()[0].item()
    values = []
    for delta in (1e-5, -1e-5):
        with torch.no_grad():
            param.flatten()[0] = original + delta
        t = obj.terms(np.array([0]), store.collate([0]), {'forces': torch.zeros((3, 3), dtype=torch.float64)})
        values.append((t['sr'] + t['lr']).item())
    with torch.no_grad():
        param.flatten()[0] = original
    assert analytic == pytest.approx((values[0] - values[1]) / 2e-5, rel=3e-3, abs=1e-7)

    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        gpu_store = QNEPDataStore(training_structures(frames, cfg, 'compact'), device, torch.float32, cfg)
        gpu_model = model.float().to(device)
        gpu = IonLoss(tmp_path / 'ion.json', settings, frames, cfg, gpu_model, gpu_store,
                      'auto', 'compact', use_cuda=True)
        assert gpu.graph_ready and gpu.geometry.matrix.shape[0] == 4
        ids = torch.tensor([0], device=device)
        forces = torch.zeros((1, 3, 3), device=device)
        regular = gpu.terms(np.array([0]), gpu_store.collate([0]), {'forces': forces.reshape(-1, 3)})
        graph = gpu.graph_loss(ids, torch.ones(1, device=device), {'forces': forces}, {}, 1.)
        param = gpu_model.fitting_nets[0].w0
        expected = regular['sr'] + regular['lr']
        torch.testing.assert_close(graph, expected, rtol=2e-4, atol=1e-6)
        torch.testing.assert_close(torch.autograd.grad(graph, param)[0],
                                   torch.autograd.grad(expected, param)[0], rtol=2e-3, atol=1e-6)
        with pytest.raises(ValueError, match='force-only.*virial'):
            gpu.geometry.forward(ids, virial=True)
