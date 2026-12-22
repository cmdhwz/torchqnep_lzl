import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_ion_loss import make_case
from torchnep_qnep.ion_loss import resolve_weights, validation_response
from torchnep_qnep.train import _save_model, parse_qnep_in


def case(tmp_path, **extra):
    lattice = "24 0 0 0 24 0 0 0 24"
    atoms = [('Cl', 0, 0, 0), ('H', 1, 0, 0), ('O', 0, 2, 0), ('H', 4, 0, 0)]
    header = f'4\nLattice="{lattice}" Properties=species:S:1:pos:R:3:forces:R:3 energy=0 pbc="T T T"\n'
    frames = []
    for x, y in [(0,0), (1,0), (-1,0), (0,1), (0,-1)]:
        frames.append(header + f'Cl {x*.02} {y*.02} 0 0 0 0\nH 1 0 0 {x} {y} 0\nO 0 2 0 {x} 0 0\nH 4 0 0 0 {y} 0\n')
    (tmp_path / 'pairs.xyz').write_text(''.join(frames))
    spec = dict(file='pairs.xyz', f0=1., k_min={'sr': {'Cl-H': .01, 'Cl-O': .01}},
                pairs=[dict(parent=0, ion=0, h=.02, directions=[
                    dict(plus=1, minus=2, direction=[1,0,0]),
                    dict(plus=3, minus=4, direction=[0,1,0])])])
    return make_case(tmp_path, lattice, atoms, dict(weights=dict(ion=0,shell=0,sr=1,lr=0),
                                                  response=spec, **extra)), spec


def test_multiaxis_and_detail(tmp_path):
    (obj, store, model), spec = case(tmp_path, sr_group_weights={'Cl-H': 3})
    assert len(obj.pools['Cl']) == 2
    assert obj.direction_summary[0]['rank'] == 2
    cfg = parse_qnep_in(tmp_path / 'nep.in')
    val = validation_response(tmp_path/'ion.json', dict(spec, channels=['sr_oh'], detail_radii={'Cl-H':2.8}),
                              cfg, model, store, 'auto', 'compact')
    report = val.validation_metrics(2)
    bins = report['detail']['sr_oh']['Cl-H']
    assert bins['inner']['atoms'] == bins['outer']['atoms'] == 2
    assert bins['all']['rmse'] == pytest.approx(report['by_channel']['sr_oh']['Cl-H']['rmse'])
    assert val.validation_metrics(2)['detail'] == report['detail']


@pytest.mark.parametrize('bad', [{'H-Cl': 2}, {'Cl-H': -1}, {'Cl-H': True}, {'Na-H': float('nan')}, []])
def test_bad_group_weights(bad):
    with pytest.raises(ValueError, match="group_weights"):
        resolve_weights({'lr_group_weights':bad})


def test_weights_all_channels_and_gradient(tmp_path):
    from torchnep_qnep.ion_loss import _group_weights, _weighted_responses
    cfg = {'sr_group_weights':{'Cl-H':3., 'Na-Cl':.2}, 'lr_group_weights':{'Na-O':0., 'Cl-Cl':.5}}
    w = _group_weights(cfg, torch.device('cpu'), torch.float32)
    counts = torch.tensor([0,0,2,1, 2,0,0,0, 1,1,0,0, 0,0,1,1.])
    err = torch.arange(1.,17.,requires_grad=True)
    v = _weighted_responses(err,counts,torch.ones_like(err),w)
    ref = torch.stack([(err[2]/6+err[3])/4,err[4]*0,(err[8]+.2*err[9])/3.6,(err[14]+.5*err[15])/4.5])
    torch.testing.assert_close(v,ref)
    torch.testing.assert_close(torch.autograd.grad(v.sum(),err)[0],torch.autograd.grad(ref.sum(),err)[0])
    assert _group_weights({}, 'cpu', torch.float32) is None


def test_export_once_per_format(tmp_path):
    calls = []
    def save(path, *args):
        calls.append(path)
        Path(path).write_text('model')
    m = SimpleNamespace(save_qnep_txt=save,save_qnep_legacy=save)
    _save_model(m,tmp_path,1,2,('a.txt','b.txt'),True)
    assert len(calls)==2
    assert sorted(p.name for p in tmp_path.iterdir()) == ['a.txt','a_legacy.txt','b.txt','b_legacy.txt']
    (tmp_path/'a.txt').write_text('changed')
    assert (tmp_path/'b.txt').read_text() == 'model'


def test_multiaxis_reject_bad_parent_and_axes():
    from torchnep_qnep.ion_loss import _pairs
    item = dict(plus=1, minus=2, direction=[1,0,0])
    for entries in [[dict(item, h=None)], [item, dict(item, plus=3, minus=4, direction=[-1,0,0])],
                    [dict(item, minus=0)], [dict(item, plus=2)]]:
        with pytest.raises(ValueError):
            list(_pairs([dict(parent=0, ion=0, h=.02, directions=entries)]))


def test_conflict_no_common_labels():
    import numpy as np
    from test_gradient_probe import Model, Store
    from torchnep_qnep.gradient_probe import probe_gradients
    class Split(Store):
        def collate(self, ids):
            return dict(super().collate(ids), has_e=ids[0]==0, has_f=ids[0]==1)
    report = probe_gradients(Model(), Split(), np.arange(2), 1, "torch",
        dict(lambda_e=1.,lambda_f=1.,lambda_v=0.,lambda_q=0.),
        None,None,None,2,{},mode="basic",conflicts=True)
    assert report['conflicts'] == [dict(a="E",b="F",cosine=None)]


def test_detail_change_keeps_winner(tmp_path):
    from torchnep_qnep import train_qnep
    (_, _, _), spec = case(tmp_path)
    valid = tmp_path / "valid.xyz"
    valid.write_text((tmp_path/"train.xyz").read_text())
    options = tmp_path/"accuracy.json"
    options.write_text(json.dumps(dict(score_weights={"sr_cl_h":1.},
                                      balanced={"tolerances":{"sr_cl_h":.1}})))
    ion = tmp_path/"ion.json"
    spec.update(channels=["sr_oh"])
    def run(n):
        ion.write_text(json.dumps(dict(enabled=True,validation_response=spec)))
        return train_qnep(str(tmp_path/"nep.in"),str(tmp_path/"train.xyz"),valid_file=str(valid),
                          accuracy_config=options,ion_config=str(ion),output_dir=tmp_path/"out",
                          num_epochs=n,restart=n>1,device="cpu",run_seed=7)
    run(1)
    ck = tmp_path/"out/checkpoint.pt"
    state = torch.load(ck,weights_only=False)
    for key in ("selection","balanced"):
        state[key]["best"] = 0.
    torch.save(state,ck)
    spec["detail_radii"] = {"Cl-H":2.8}
    result = run(2)
    assert result["best_balanced_epoch"] == result["best_physics_epoch"] == 1
