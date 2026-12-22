import torch
import pytest
from types import SimpleNamespace
from torchnep_qnep.initialization import orthogonalize_radial

def test_orthogonal_rows_and_norms():
    torch.manual_seed(2)
    c = torch.randn(2, 2, 3, 5)
    model = SimpleNamespace(c_param_2=c.clone())
    orthogonalize_radial(model)
    gram = model.c_param_2 @ model.c_param_2.transpose(-1, -2)
    assert torch.allclose(gram, torch.diag_embed(c.square().sum(-1)), atol=1e-6)
    assert (model.c_param_2[..., 0, :] * c[..., 0, :]).sum(-1).min() > 0

def test_too_many_rows():
    with pytest.raises(ValueError):
        orthogonalize_radial(SimpleNamespace(c_param_2=torch.randn(1, 1, 4, 3)))


def test_standardization_multibatch(monkeypatch):
    from torchnep_qnep.initialization import standardize_descriptors
    from torchnep import ops
    data = torch.tensor([[1., 7.], [2., 7.], [4., 7.], [8., 7.]])
    class Store:
        n, dtype, device = 4, torch.float32, torch.device("cpu")
        def collate(self, ids):
            result = dict.fromkeys(["fk_ang", "blm", "pair_i_rad", "pair_j_rad", "pair_i_ang", "pair_j_ang"], None)
            result.update(fk_rad=data[ids], atom_types=torch.tensor([0, 0, 1, 1])[ids], N=len(ids))
            return result
    monkeypatch.setattr(ops, "compute_descriptors_cached", lambda x, *args, **kwargs: x)
    nets = [SimpleNamespace(w0=torch.ones(2, 1), b0=torch.zeros(1)) for _ in range(3)]
    m = SimpleNamespace(dim=2, fitting_nets=nets, q_scaler=torch.ones(2), c_param_2=None, c_param_3=None, n_max_radial=0, n_max_angular=0, l_max_3b=0, has_q_222=False, has_q_1111=False, has_q_112=False, num_lm=0, _c3b=None, _c4b=None, _c5b=None, _c4b2=None, has_q_123=False, has_q_233=False, has_q_134=False)
    standardize_descriptors(m, Store(), 3, "test")
    assert torch.allclose(m.q_scaler, torch.tensor([1/7, 1.]))
    for i, subset in enumerate((data[:2], data[2:])):
        mean = subset.mean(0)
        std = subset.std(0, unbiased=False)
        denom = torch.maximum(std, torch.tensor([7/6, 1.]))
        gain = torch.tensor([7., 1.]) / denom
        factor = (torch.ones(2).norm() / gain.norm())
        expected = ((subset - mean) / denom).sum(1) * factor
        actual = (subset * m.q_scaler) @ nets[i].w0 - nets[i].b0
        assert torch.allclose(actual[:, 0], expected, atol=1e-6)
    assert torch.equal(nets[2].w0, torch.ones(2, 1))


@pytest.mark.parametrize("mode", [0, 2])
def test_real_models_batched_equivalence(mode):
    import copy
    import numpy as np
    from torchnep_qnep.data import QNEPDataStore, training_structures
    from torchnep_qnep.model import QNEPModel
    from torchnep_qnep.initialization import standardize_descriptors
    cfg = dict(type_names=["C"], num_types=1, charge_mode=mode, cutoff_radial=4., cutoff_angular=3.5, n_max_radial=1, n_max_angular=1, basis_size_radial=2, basis_size_angular=2, neuron=4, l_max=[2, 2, 0])
    frames = [dict(natoms=2, species=["C", "C"], cell=np.eye(3)*8, positions=np.array([[0., 0., 0.], [x, 0., 0.]]), energy=0., forces=np.zeros((2, 3)), charge=0.) for x in (1.2, 1.4, 1.7)]
    store = QNEPDataStore(training_structures(frames, cfg, "compact"), torch.device("cpu"), torch.float64, cfg)
    a = QNEPModel(cfg).double()
    b = copy.deepcopy(a)
    metric_model = copy.deepcopy(a)
    original_radial = metric_model.c_param_2.detach().clone()
    orthogonalize_radial(metric_model, store, 0.01)
    torch.testing.assert_close(metric_model.c_param_2.norm(dim=-1), original_radial.norm(dim=-1))
    assert torch.isfinite(metric_model.c_param_2).all()
    original = a.fitting_nets[0].w0.detach().clone()
    standardize_descriptors(a, store, 1, "auto")
    standardize_descriptors(b, store, 3, "auto")
    torch.testing.assert_close(a.q_scaler, b.q_scaler)
    torch.testing.assert_close(a.fitting_nets[0].w0, b.fitting_nets[0].w0)
    torch.testing.assert_close(a.fitting_nets[0].b0, b.fitting_nets[0].b0)
    torch.testing.assert_close(a.fitting_nets[0].w0.norm(), original.norm())

def test_near_constant_threshold(monkeypatch):
    from torchnep_qnep.initialization import standardize_descriptors
    from torchnep import ops
    values = torch.tensor([[1., 2.], [1. + 1e-7, 3.]], dtype=torch.float32)
    class Store:
        n, dtype, device = 2, torch.float32, torch.device("cpu")
        def collate(self, ids):
            b = dict.fromkeys(["fk_ang", "blm", "pair_i_rad", "pair_j_rad", "pair_i_ang", "pair_j_ang"], None)
            b.update(fk_rad=values[ids], atom_types=torch.zeros(len(ids), dtype=torch.long), N=len(ids))
            return b
    monkeypatch.setattr(ops, "compute_descriptors_cached", lambda x, *args, **kwargs: x)
    net = SimpleNamespace(w0=torch.ones(2, 1), b0=torch.zeros(1))
    m = SimpleNamespace(dim=2, fitting_nets=[net], q_scaler=torch.ones(2), c_param_2=None, c_param_3=None, n_max_radial=0, n_max_angular=0, l_max_3b=0, has_q_222=False, has_q_1111=False, has_q_112=False, num_lm=0, _c3b=None, _c4b=None, _c5b=None, _c4b2=None, has_q_123=False, has_q_233=False, has_q_134=False)
    standardize_descriptors(m, Store(), 1, "auto")
    assert m.q_scaler[0] == 1
    torch.testing.assert_close(net.w0.norm(), torch.tensor(2.).sqrt())
    assert torch.allclose((values.mean(0) * m.q_scaler) @ net.w0 - net.b0, torch.zeros(1))


def test_zero_weights_are_finite(monkeypatch):
    from torchnep_qnep.initialization import standardize_descriptors
    from torchnep import ops
    class Store:
        n, dtype, device = 1, torch.float32, torch.device("cpu")
        def collate(self, ids):
            b = dict.fromkeys(["fk_ang", "blm", "pair_i_rad", "pair_j_rad", "pair_i_ang", "pair_j_ang"], None)
            b.update(fk_rad=torch.tensor([[1., 2.]]), atom_types=torch.zeros(1, dtype=torch.long), N=1)
            return b
    monkeypatch.setattr(ops, "compute_descriptors_cached", lambda x, *args, **kwargs: x)
    net = SimpleNamespace(w0=torch.zeros(2, 1), b0=torch.ones(1))
    m = SimpleNamespace(dim=2, fitting_nets=[net], q_scaler=torch.ones(2), c_param_2=None, c_param_3=None, n_max_radial=0, n_max_angular=0, l_max_3b=0, has_q_222=False, has_q_1111=False, has_q_112=False, num_lm=0, _c3b=None, _c4b=None, _c5b=None, _c4b2=None, has_q_123=False, has_q_233=False, has_q_134=False)
    standardize_descriptors(m, Store(), 1, "auto")
    assert torch.equal(net.w0, torch.zeros_like(net.w0))
    assert torch.equal(net.b0, torch.ones_like(net.b0))


def test_metric_orthogonality_and_missing_pairs():
    class Store:
        n, device, dtype = 1, torch.device('cpu'), torch.float32
        def collate(self, ids):
            return dict(atom_types=torch.tensor([0, 0, 0]), pair_i_rad=torch.tensor([0, 1, 2]), pair_j_rad=torch.tensor([1, 2, 0]), fk_rad=torch.tensor([[1., 2., 0.], [0., 1., 2.], [2., 0., 1.]]))
    torch.manual_seed(4)
    c = torch.randn(2, 2, 2, 3)
    m = SimpleNamespace(c_param_2=c.clone())
    orthogonalize_radial(m, Store(), 0.1)
    x = Store().collate([0])['fk_rad']
    g = x.T @ x
    g += 0.1 * g.diagonal().mean() * torch.eye(3)
    result = m.c_param_2[0, 0] @ g @ m.c_param_2[0, 0].T
    assert result[0, 1].abs() < 1e-5
    torch.testing.assert_close(m.c_param_2.norm(dim=-1), c.norm(dim=-1))
    fallback = SimpleNamespace(c_param_2=c.clone())
    orthogonalize_radial(fallback)
    torch.testing.assert_close(m.c_param_2[1], fallback.c_param_2[1])
