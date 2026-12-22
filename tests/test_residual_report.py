from types import SimpleNamespace
import json
import numpy as np
import torch
import pytest
from torchnep_qnep.accuracy import load_config
from torchnep_qnep.predict import write_parity_files

@pytest.mark.parametrize('cfg', [{'lr_multipliers': {'radial': True}}, {'lr_multipliers': {'bad': 1}}, {'stage2_keep_moments': 1}, {'residual_top_k': 0}, {'gradient_interval': 1}, {'gradient_targets': {}, 'gradient_batches': 1, 'gradient_bounds': [2, 3]}])
def test_invalid(tmp_path, cfg):
    p = tmp_path / 'config.json'
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        load_config(p)

def test_cached_report_masks(tmp_path):
    store = SimpleNamespace(natoms=[1, 2], dtype=torch.float32, _nat_t=torch.tensor([1, 2]), _energy_t=torch.tensor([1., 0.]), _f_all=torch.zeros(3, 3), has_forces=True, has_virial=False, has_virial_flag=[False, False], has_energy_flag=[True, False], has_forces_flag=[False, True], energy_offsets=np.array([10., 20.]))
    out = [(torch.tensor([2., 9.]), torch.zeros(3), torch.tensor([[7., 7., 7.], [1., 1., 1.], [2., 2., 2.]]), None)]
    frames = [{'species': ['H'], 'config_type': 'a'}, {'species': ['H', 'O'], 'config_type': 'a', 'case_id': 'x'}]
    frames[0]["pressure_nominal_GPa"] = "10"
    frames[1]["pressure_nominal_GPa"] = "10.0"
    write_parity_files(SimpleNamespace(charge_mode=False), store, str(tmp_path), 'train', {}, cached_outputs=out, residual_top_k=2, residual_frames=frames)
    data = json.loads((tmp_path / 'residual_train.json').read_text())
    assert data['hardest_energy'] == [{'index': 0, 'error': 1.0}]
    assert data['hardest_force'][0]['case_id'] == 'x'
    assert data['force_by_element']['H'] == {'rmse': 1.0, 'components': 3}
    assert data['groups']['config_type']['a']['energy_frames'] == 1
    assert data['groups']['config_type']['a']['force_components'] == 6
    assert data['groups']['pressure_nominal_GPa'] == {'10': data['groups']['config_type']['a']}


def test_extxyz_metadata_opt_in(tmp_path):
    from torchnep_qnep.data import read_qnep_xyz
    p = tmp_path / "frames.xyz"
    p.write_text('1\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 energy=0 config_type="ice type" pressure_nominal_GPa=2 case_id=c1\nH 0 0 0\n')
    assert "config_type" not in read_qnep_xyz(str(p))[0]
    f = read_qnep_xyz(str(p), residual_metadata=True)[0]
    assert (f["config_type"], f["pressure_nominal_GPa"], f["case_id"]) == ("ice type", "2", "c1")


def test_cached_directional_groups(tmp_path):
    store = SimpleNamespace(
        natoms=[2, 2, 1], dtype=torch.float32, _nat_t=torch.tensor([2, 2, 1]),
        _energy_t=torch.zeros(3), _f_all=torch.ones(5, 3), has_forces=True,
        has_virial=False, has_virial_flag=[False]*3, has_energy_flag=[False]*3,
        has_forces_flag=[True, True, False])
    residuals = torch.tensor([[3., 4., -2.], [0., 0., 6.], [0., 1., 4.],
                              [-1., 1., 0.], [99., 99., 99.]])
    out = [(torch.zeros(3), torch.zeros(5), residuals + 1, None)]
    frames = [
        dict(species=["Ti", "S"], pressure_nominal_GPa="5", config_type="a"),
        dict(species=["Ti", "Ti"], pressure_nominal_GPa="5.0", config_type="b"),
        dict(species=["Ti"], config_type="c")]
    write_parity_files(SimpleNamespace(charge_mode=False), store, str(tmp_path), "test", {},
                       cached_outputs=out, residual_top_k=1, residual_frames=frames)
    data = json.loads((tmp_path / "residual_test.json").read_text())
    ti = dict(rmse_z=np.sqrt(20/3), components_z=3, rmse_xy=np.sqrt(28/6), components_xy=6)
    assert data["force_directions_by_element"]["Ti"] == pytest.approx(ti)
    pressure = data["groups"]["pressure_nominal_GPa"]["5"]["force_by_element"]
    assert pressure["Ti"] == pytest.approx(dict(ti, rmse=np.sqrt(48/9), components=9))
    assert pressure["S"]["rmse_z"] == 6
    types = data["groups"]["config_type"]
    assert types["a"]["force_by_element"]["Ti"]["rmse_xy"] == pytest.approx(np.sqrt(25/2))
    assert types["b"]["force_by_element"]["Ti"]["components"] == 6
    assert types["c"]["force_by_element"] == {}
