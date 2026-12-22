import pytest
import torch

from torchnep_qnep.iso_loss import IsoLoss


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_iso_energy_and_gradient(device):
    class Store:
        dtype = torch.float64

        def __init__(self):
            self.device = torch.device(device)

        def collate(self, ids):
            return dict(ktab=None, ktab_off=None, batch_kidx=None, batch_koff=None,
                        struct_idx=torch.tensor([0, 1], device=device))

    class Model:
        p = torch.tensor(2., dtype=torch.float64, device=device, requires_grad=True)
        b1 = 160.

        def compute_properties_qnep(self, *args, **kwargs):
            assert kwargs['relative_energy']
            return {'Etot': torch.stack((self.p, self.p * 3))}

    frames = [dict(species=['Na', 'Cl'], cell=torch.eye(3), charge=0, energy=e)
              for e in (1., 2.)]
    model = Model()
    iso = IsoLoss(dict(e0=2, d0=4, pairs=[dict(a=0, b=1, weight=1)]),
                  frames, Store(), model, None)
    pending = {}
    loss = iso.loss(None, None, pending)
    assert torch.allclose(loss, loss.new_tensor(2.25))
    loss.backward()
    assert torch.allclose(model.p.grad, loss.new_tensor(3.))
    assert pending['iso_total_error'][0] == -3


def test_large_reference_and_swapped_pair():
    class Store:
        device = torch.device('cpu')
        dtype = torch.float32

    class Geometry:
        def forward(self, ids, **kwargs):
            relative = torch.tensor([0.001, 0.003], dtype=torch.float32)
            return {'Etot': relative + 60725., 'E_relative': relative[ids.long()]}

    frames = [dict(species=['Na', 'Cl'], cell=torch.eye(3), charge=0, energy=e)
              for e in (-60725., -60724.999)]
    losses = []
    for a, b in ((0, 1), (1, 0)):
        iso = IsoLoss(dict(e0=1, d0=1, pairs=[dict(a=a, b=b)]), frames, Store(), None, None)
        pending = {}
        losses.append(iso.loss(Geometry(), None, pending))
        assert torch.allclose(pending['iso_total_error'].abs(), torch.tensor([0.001]), atol=1e-7)
    assert torch.allclose(losses[0], losses[1])


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_real_fp32_iso_independent_of_large_bias(tmp_path, device):
    from torchnep_qnep import QNEPModel, parse_qnep_in
    from torchnep_qnep.data import QNEPDataStore, read_qnep_xyz, training_structures
    from test_nep import INPUT

    config = tmp_path / 'nep.in'
    config.write_text(INPUT.replace('type 2 Si O', 'type 2 Na Cl').replace('model nep', 'model qnep2'))
    xyz = tmp_path / 'train.xyz'
    xyz.write_text(''.join(
        '2\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3 '
        f'energy={energy} pbc="T T T" charge=0\nNa 4 4 4\nCl {x} 4 4\n'
        for x, energy in ((6.5, -1.0), (6.6, -0.999))))
    cfg = parse_qnep_in(config)
    frames = read_qnep_xyz(xyz)
    structures = training_structures(frames, cfg, 'compact')
    store = QNEPDataStore(structures, torch.device(device), torch.float32, cfg)
    torch.manual_seed(17)
    model = QNEPModel(cfg).float().to(device)
    iso = IsoLoss(dict(e0=1, d0=1, pairs=[dict(a=0, b=1)]), frames, store, model, 'auto')
    pair_iso = IsoLoss(dict(e0=1, d0=1, pairwise_energy=True, pairs=[dict(a=0, b=1)]), frames, store, model, 'auto')
    ordinary_pending, pair_pending = {}, {}
    ordinary_loss = iso.loss(None, None, ordinary_pending)
    pair_loss = pair_iso.loss(None, None, pair_pending)
    ordinary_grad = torch.autograd.grad(ordinary_loss, model.fitting_nets[0].w1)[0]
    pair_grad = torch.autograd.grad(pair_loss, model.fitting_nets[0].w1)[0]
    torch.testing.assert_close(pair_pending['iso_total_error'], ordinary_pending['iso_total_error'], rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(pair_grad, ordinary_grad, rtol=1e-4, atol=1e-6)
    if device == 'cuda':
        from torchnep_qnep.fast import Geometry
        geometry = Geometry(model, store)
        cached_pending = {}
        cached_loss = pair_iso.loss(geometry, None, cached_pending)
        cached_grad = torch.autograd.grad(cached_loss, model.fitting_nets[0].w1)[0]
        torch.testing.assert_close(cached_pending['iso_total_error'], pair_pending['iso_total_error'], rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(cached_grad, pair_grad, rtol=1e-4, atol=1e-6)
    results = []
    for bias in (0., 100000.):
        model.b1.data.fill_(bias)
        pending = {}
        loss = iso.loss(None, None, pending)
        gradients = torch.autograd.grad(loss, model.fitting_nets[0].w1)[0]
        results.append((loss.detach(), gradients, pending['iso_total_error']))
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_pairwise_energy_matching_and_cancellation():
    class Store:
        device = torch.device('cpu')
        dtype = torch.float32

    class Geometry:
        def forward(self, ids, **kwargs):
            return {'Ei_relative': torch.tensor([[1.e8, 1., 0.], [2., 1.e8, 0.]]),
                    'E_elec': torch.tensor([0.25, 0.5])}

    frames = [dict(species=s, cell=torch.eye(3), charge=0, energy=0.)
              for s in (['Na', 'Cl'], ['Cl', 'Na'])]
    iso = IsoLoss(dict(e0=1, d0=1, pairwise_energy=True, pairs=[dict(a=0, b=1)]),
                  frames, Store(), None, None)
    pending = {}
    iso.loss(Geometry(), None, pending)
    torch.testing.assert_close(pending['iso_total_error'], torch.tensor([-1.25]))
    with pytest.raises(ValueError, match='pairwise_energy'):
        IsoLoss(dict(e0=1, d0=1, pairwise_energy=1, pairs=[]), frames, Store(), None, None)
