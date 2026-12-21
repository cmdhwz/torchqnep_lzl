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
            return {'Ei': torch.stack((self.p, self.p * 3)) - self.b1,
                    'E_elec': torch.zeros(2, dtype=self.p.dtype, device=device)}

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
