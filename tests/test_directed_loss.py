import pytest
import torch
from torchnep_qnep.directed_loss import (compute_d3_loss, compute_axial_loss, compute_collective_loss,
                                    compute_fc_loss, compute_angular_extra_loss, compute_ti_thermal_loss)

S = dict(sigma_D=.3, sigma_axial_E=.5, sigma_axial_F=.01, sigma_collective_E=.2,
         sigma_collective_F=.005, sigma_angular_E=.15, sigma_angular_F=.003,
         sigma_Gz=.3, sigma_T=.035, FC_shell_floor=.2, FC_atom_floor=.02)

def test_directed_losses_equal_reference_and_gradients():
    e = {('train', i): torch.tensor(float(i)/1000, dtype=torch.float64, requires_grad=True) for i in range(5)}
    f = {('train', i): torch.full((3, 3), float(i)/100, dtype=torch.float64, requires_grad=True) for i in range(5)}
    er = {k: v.detach().clone() for k,v in e.items()}
    fr = {k: v.detach().clone() for k,v in f.items()}
    pair = (e,f); ref = (er,fr)
    calls = [lambda: compute_d3_loss(dict(plus=1,minus=0,n=1),e,er,S),
             lambda: compute_axial_loss(dict(center=0,state=1,n=1,atoms=[0],axis=[0,0,1]),pair,ref,S),
             lambda: compute_collective_loss(dict(center=0,chain=1,all=2,chain_atoms=[0],all_atoms=[0,1],axis=[0,0,1]),pair,ref,S),
             lambda: compute_fc_loss(dict(first=0,second=1,dq=.05,axis=[0,0,1],shells=[dict(atoms=[0],weight=1)]),f,fr,S),
             lambda: compute_angular_extra_loss(dict(ring_E=dict(state=1,ref=0,n=1),ring_F=dict(state=1,atoms=[0],directions=[[0,1,0]]),gz=dict(com60=1,free60=0,com150=3,free150=2,n=1)),pair,ref,S),
             lambda: compute_ti_thermal_loss(dict(state=1,atoms=[0],axis=[0,0,1]),f,fr,S)]
    for call in calls:
        value = call()
        assert value.item() == 0
        assert value.requires_grad
        value.backward()

def test_signed_d3_and_force_constant():
    e = {('train',0): torch.tensor(0.,dtype=torch.float64), ('train',1): torch.tensor(.001,dtype=torch.float64)}
    ref = {k: torch.zeros_like(v) for k,v in e.items()}
    assert torch.isclose(compute_d3_loss(dict(plus=1,minus=0,n=2),e,ref,S),torch.tensor((.5/.3)**2,dtype=torch.float64))
    f = {('train',0): torch.zeros((1,3),dtype=torch.float64), ('train',1): torch.tensor([[0.,0.,.01]],dtype=torch.float64)}
    z = {k: torch.zeros_like(v) for k,v in f.items()}
    g = dict(first=0,second=1,dq=-.05,axis=[0,0,1],shells=[dict(atoms=[0],weight=1)])
    assert torch.isclose(compute_fc_loss(g,f,z,S),torch.tensor((1+100)/2,dtype=torch.float64))

def test_thermal_orthogonal_definition():
    f={('train',0): torch.tensor([[1.,2.,3.]], dtype=torch.float64)}
    ref={('train',0): torch.zeros((1,3),dtype=torch.float64)}
    loss=compute_ti_thermal_loss(dict(state=0,atoms=[0],axis=[0,0,1]),f,ref,S)
    assert torch.isclose(loss,torch.tensor((1+4+2*9)/(4*.035**2),dtype=torch.float64))

def test_gz_includes_both_angles():
    e = {('train',i): torch.tensor(x, dtype=torch.float64) for i,x in enumerate([0.,0.,.0003,0.])}
    ref = {k: torch.zeros_like(v) for k,v in e.items()}
    g = dict(gz=dict(com60=0,free60=1,com150=2,free150=3,n=1))
    loss = compute_angular_extra_loss(g,(e,{}),(ref,{}),S)
    assert torch.isclose(loss,torch.tensor(.75,dtype=torch.float64))

def test_d3_float64_resolves_small_difference_and_gradient():
    x = torch.tensor(-10000.,dtype=torch.float64,requires_grad=True)
    e = {('train',0): x, ('train',1): x + .00003}
    ref = {('train',0): torch.tensor(-10000.,dtype=torch.float64), ('train',1): torch.tensor(-10000.,dtype=torch.float64)}
    loss = compute_d3_loss(dict(plus=1,minus=0,n=1),e,ref,S)
    assert torch.isclose(loss,torch.tensor(.01,dtype=torch.float64),rtol=1e-6)
    assert loss.requires_grad

def test_thermal_gradient_finite_difference():
    x = torch.tensor([[.02,-.03,.04]],dtype=torch.float64,requires_grad=True)
    ref={('train',0): torch.zeros_like(x)}
    g=dict(state=0,atoms=[0],axis=[0.,0.,1.])
    assert torch.autograd.gradcheck(lambda y: compute_ti_thermal_loss(g,{('train',0): y},ref,S),(x,))

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_evaluate_all_terms_diagnostics_and_gradients(dtype):
    from torchnep_qnep.directed_loss import DirectedLoss
    calc=DirectedLoss.__new__(DirectedLoss)
    calc.scales=S; calc.partial=[]
    calc.reference_e={('train',i): torch.tensor(float(i)*.001,dtype=dtype) for i in range(5)}
    calc.reference_f={('train',i): torch.zeros((3,3),dtype=dtype) for i in range(5)}
    e={k:(v.clone()+.0001*(i+1)).requires_grad_() for i,(k,v) in enumerate(calc.reference_e.items())}
    f={k:(v.clone()+.001*(i+1)).requires_grad_() for i,(k,v) in enumerate(calc.reference_f.items())}
    axis=torch.tensor([0.,0.,1.],dtype=dtype)
    selected={
      'd3':dict(id='d',pressure_GPa=0,plus=1,minus=0,n=1),
      'axial':dict(id='a',pressure_GPa=0,center=0,state=1,n=1,atoms=[0],axis=axis),
      'collective':dict(id='c',pressure_GPa=0,center=0,chain=1,all=2,chain_atoms=[0],all_atoms=[0,1],axis=axis),
      'fc':dict(id='h',pressure_GPa=0,first=0,second=1,dq=.05,axis=axis,shells=[dict(name='self',atoms=[0],weight=1)]),
      'ring_E':dict(id='re',pressure_GPa=0,state=1,ref=0,n=1),
      'ring_F':dict(id='rf',pressure_GPa=0,state=1,atoms=[0],directions=torch.tensor([[0.,1.,0.]],dtype=dtype)),
      'gz':dict(id='gz',pressure_GPa=0,com60=1,free60=0,com150=3,free150=2,n=1),
      'thermal':dict(id='t',pressure_GPa=0,state=1,atoms=[0,1],axis=axis,radial=torch.tensor([[1.,0.,0.],[0.,0.,0.]],dtype=dtype),mask=[True,False]),
    }
    losses,diag=calc.evaluate(selected,e,f)
    assert set(losses)==set(calc.terms)
    pair=(e,f); ref=(calc.reference_e,calc.reference_f)
    expected={
        'd3':compute_d3_loss(selected['d3'],e,ref[0],S),
        'axial':compute_axial_loss(selected['axial'],pair,ref,S),
        'collective':compute_collective_loss(selected['collective'],pair,ref,S),
        'fc':compute_fc_loss(selected['fc'],f,ref[1],S),
        'angular':compute_angular_extra_loss({k:selected[k] for k in ('ring_E','ring_F','gz')},pair,ref,S),
        'thermal':compute_ti_thermal_loss(selected['thermal'],f,ref[1],S),
    }
    inputs=list(e.values())+list(f.values())
    for term in calc.terms:
        assert torch.allclose(losses[term],expected[term],rtol=1e-11,atol=1e-12)
        actual_grad=torch.autograd.grad(losses[term],inputs,retain_graph=True,allow_unused=True)
        expected_grad=torch.autograd.grad(expected[term],inputs,retain_graph=True,allow_unused=True)
        for actual, reference in zip(actual_grad,expected_grad):
            assert (actual is None) == (reference is None)
            if actual is not None: assert torch.allclose(actual,reference,rtol=1e-10,atol=1e-10)
    assert all(v.dtype == dtype for v in losses.values())
    assert all(v.dtype == dtype for v in diag['metrics'].values())
    assert len(diag['groups'])==8
    assert any('self_shell_eV_per_A2' in k for k in diag['metrics'])
    assert any('radial_valid_count' in k and v.item()==1 for k,v in diag['metrics'].items())
    for loss in losses.values():
        grad=torch.autograd.grad(loss,list(e.values())+list(f.values()),retain_graph=True,allow_unused=True)
        assert any(v is not None and torch.isfinite(v).all() for v in grad)

def test_axial_projection_and_collective_normalization():
    e={('train',i):torch.tensor(v,dtype=torch.float64) for i,v in enumerate([0.,.001,.002])}
    f={('train',i):torch.tensor([[0.,0.,float(i)],[0.,0.,float(i)]],dtype=torch.float64) for i in range(3)}
    er={k:torch.zeros_like(v) for k,v in e.items()}; fr={k:torch.zeros_like(v) for k,v in f.items()}
    g=dict(center=0,chain=1,all=2,chain_atoms=[0],all_atoms=[0,1],axis=[0,0,1])
    expected=(0+1/.005**2)/2
    assert torch.isclose(compute_collective_loss(g,(e,f),(er,fr),S),torch.tensor(expected,dtype=torch.float64))
    a=dict(center=0,state=1,n=1,atoms=[0],axis=[0,0,-1])
    assert torch.isclose(compute_axial_loss(a,(e,f),(er,fr),S),torch.tensor(((1/.5)**2+(1/.01)**2)/2,dtype=torch.float64))

def test_tangential_alternating_signs():
    f={('train',0):torch.tensor([[0.,1.,0.],[0.,-1.,0.]],dtype=torch.float64)}
    r={('train',0):torch.zeros((2,3),dtype=torch.float64)}
    g={'ring_F':dict(state=0,atoms=[0,1],directions=[[0,1,0],[0,-1,0]])}
    result=compute_angular_extra_loss(g,({},f),({},r),S)
    assert torch.isclose(result,torch.tensor((1/.003)**2,dtype=torch.float64))

def test_d3_swap_predicted_sign_against_fixed_reference():
    e={('train',0):torch.tensor(0.,dtype=torch.float64),('train',1):torch.tensor(.0003,dtype=torch.float64)}
    r={k:v.clone() for k,v in e.items()}
    g=dict(plus=1,minus=0,n=1)
    assert compute_d3_loss(g,e,r,S)==0
    swapped={('train',0):e['train',1],('train',1):e['train',0]}
    assert torch.isclose(compute_d3_loss(g,swapped,r,S),torch.tensor(4.,dtype=torch.float64))

def test_independent_backward_matches_combined():
    def objective(x):
        e={('train',0):x[0],('train',1):x[1]}
        ref={k:torch.zeros_like(v) for k,v in e.items()}
        directed=compute_d3_loss(dict(plus=1,minus=0,n=1),e,ref,S)
        return x.square().sum(),directed
    x=torch.tensor([.001,.002],dtype=torch.float64,requires_grad=True)
    native,directed=objective(x); (native+directed).backward(); expected=x.grad.clone()
    x=torch.tensor([.001,.002],dtype=torch.float64,requires_grad=True)
    native,directed=objective(x); native.backward(); directed.backward()
    assert torch.allclose(x.grad,expected)

def test_zero_lambda_preserves_loss_and_gradient():
    x=torch.tensor([.001,.002],dtype=torch.float64,requires_grad=True)
    native=x.square().sum(); native.backward(); expected=x.grad.clone()
    y=x.detach().clone().requires_grad_(); e={('train',0):y[0],('train',1):y[1]}; ref={k:torch.zeros_like(v) for k,v in e.items()}
    loss=y.square().sum()+0*compute_d3_loss(dict(plus=1,minus=0,n=1),e,ref,S)
    loss.backward()
    assert loss==native and torch.equal(y.grad,expected)

def test_selection_reproducible_and_whole_groups():
    from torchnep_qnep.directed_loss import DirectedLoss
    calc=DirectedLoss.__new__(DirectedLoss); calc.seed=42
    calc.lambdas=dict.fromkeys(calc.terms,0.); calc.lambdas['d3']=1.
    a=dict(id='a',pressure_GPa=0,plus=0,minus=1)
    b=dict(id='b',pressure_GPa=7,plus=2,minus=3)
    calc.groups={'d3':[a,b]}; calc.pools={'d3':{(0,None):[a],(7,None):[b]}}
    first=calc.select(9); assert first==calc.select(9)
    selected,refs=first
    assert refs==[('train',selected['d3']['plus']),('train',selected['d3']['minus'])]

def test_resume_state_comparison_detects_changed_schedule():
    from torchnep_qnep.directed_loss import DirectedLoss
    calc=DirectedLoss.__new__(DirectedLoss)
    calc.manifest={'groups':{}}; calc.config={'seed':42}; calc.calibration={'lambdas':{}}
    calc.total_steps=100; calc.seed=42
    saved=calc.state_dict(); calc.load_state_dict(saved)
    calc.total_steps=101
    import pytest
    with pytest.raises(ValueError,match='changed'):
        calc.load_state_dict(saved)

def test_fc_cached_reference_matches_uncached_weighted_negative_dq():
    from torchnep_qnep.directed_loss import DirectedLoss, _fc_layout
    f={('train',0):torch.tensor([[.1,.2,.3],[.0,.1,.2],[.2,.1,-.1]],dtype=torch.float64,requires_grad=True),
       ('train',1):torch.tensor([[.2,.1,.1],[.0,.3,.4],[.1,.3,.2]],dtype=torch.float64,requires_grad=True)}
    ref={k:v.detach()*.7 for k,v in f.items()}
    axis=torch.tensor([0.,0.,1.],dtype=torch.float64)
    shells=[dict(name='self',atoms=[0],weight=1.),dict(name='cross',atoms=[1,2],weight=2.)]
    g=dict(id='fc',pressure_GPa=0,first=0,second=1,dq=-.05,axis=axis,shells=shells)
    baseline=compute_fc_loss(g,f,ref,S)
    pd=f['train',1]-f['train',0]; rd=ref['train',1]-ref['train',0]
    old=[]
    for sh in shells:
        idx=torch.tensor(sh['atoms']); pp=-(pd[idx]*axis).sum(-1)/g['dq']; rp=-(rd[idx]*axis).sum(-1)/g['dq']
        delta=pp-rp
        old.append(sh['weight']*((delta.sum()/rp.sum().abs().clamp_min(S['FC_shell_floor'])).square() +
                                  (delta/rp.square().mean().sqrt().clamp_min(S['FC_atom_floor'])).square().mean())/2)
    old_loss=sum(old)/sum(sh['weight'] for sh in shells)
    torch.testing.assert_close(baseline,old_loss)
    for actual,expected in zip(torch.autograd.grad(baseline,list(f.values()),retain_graph=True),
                               torch.autograd.grad(old_loss,list(f.values()),retain_graph=True)):
        torch.testing.assert_close(actual,expected)
    reference_grad=torch.autograd.grad(baseline,list(f.values()),retain_graph=True)
    delta=ref['train',1]-ref['train',0]
    for sh in shells:
        sh['_indices']=torch.tensor(sh['atoms'],dtype=torch.long)
        phi=-(delta.index_select(0,sh['_indices'])*axis).sum(-1)/g['dq']
        sh['_ref_phi']=phi; sh['_shell_scale']=phi.sum().abs().clamp_min(S['FC_shell_floor'])
        sh['_atom_scale']=phi.square().mean().sqrt().clamp_min(S['FC_atom_floor'])
    g['_fc_layout']=_fc_layout(shells,axis.device,axis.dtype)
    idx, membership, counts, _=g['_fc_layout']
    phi=-(delta.index_select(0,idx)*axis).sum(-1)/g['dq']
    g['_fc_ref']=(phi,(membership@phi).abs().clamp_min(S['FC_shell_floor']),
                  (membership@phi.square()/counts).sqrt().clamp_min(S['FC_atom_floor']))
    calc=DirectedLoss.__new__(DirectedLoss); calc.reference_e={}; calc.reference_f=ref; calc.scales=S; calc.partial=[]
    losses, info=calc.evaluate({'fc':g},{},f)
    assert torch.allclose(losses['fc'],baseline)
    for x,y in zip(torch.autograd.grad(losses['fc'],list(f.values())),reference_grad): assert torch.allclose(x,y)
    assert all(not x.requires_grad for x in info['metrics'].values())
    assert 'fc|0|fc|cross_atom_loss' in info['metrics']

def test_thermal_empty_mask_omits_directional_diagnostics():
    from torchnep_qnep.directed_loss import DirectedLoss
    calc=DirectedLoss.__new__(DirectedLoss); calc.scales=S; calc.partial=[]; calc.reference_e={}
    calc.reference_f={('train',0):torch.zeros((2,3),dtype=torch.float64)}
    g=dict(id='t',pressure_GPa=0,state=0,atoms=[0,1],axis=[0,0,1],radial=[[0,0,0],[0,0,0]],mask=[False,False])
    losses,info=calc.evaluate({'thermal':g},{},{('train',0):torch.ones((2,3),dtype=torch.float64)})
    assert torch.isfinite(losses['thermal'])
    assert info['metrics']['thermal|0|t|radial_valid_count'].item()==0
    assert not any('radial_mse' in k for k in info['metrics'])

def test_fc_independent_interface_ignores_cached_reference_and_scales():
    axis=torch.tensor([0.,0.,1.],dtype=torch.float64)
    pred={('train',0):torch.tensor([[0.,0.,.1]],dtype=torch.float64),
          ('train',1):torch.tensor([[0.,0.,.2]],dtype=torch.float64)}
    shell=dict(name='self',atoms=[0],weight=1.,_indices=torch.tensor([0]),
               _ref_phi=torch.tensor([123.],dtype=torch.float64),
               _shell_scale=torch.tensor(123.,dtype=torch.float64),
               _atom_scale=torch.tensor(123.,dtype=torch.float64))
    group=dict(first=0,second=1,dq=.05,axis=axis,shells=[shell])
    assert compute_fc_loss(group,pred,pred,S).item()==0

def test_prediction_plan_deduplication_force_priority_and_empty():
    from torchnep_qnep.directed_loss import DirectedLoss
    calc=DirectedLoss.__new__(DirectedLoss)
    selected={'d3':dict(plus=0,minus=1),'axial':dict(center=2,state=1),
              'fc':dict(first=3,second=1),'ring_E':dict(state=0,ref=2)}
    refs=[('train',0),('train',1),('train',2),('train',1),('train',3),('train',0)]
    assert calc.prediction_plan(selected,refs)==[([1,3],True),([0,2],False)]
    assert calc.prediction_plan({},[])==[]
    assert calc.prediction_plan({'d3':dict(plus=0,minus=2)},[('train',0),('train',2)])==[([0,2],False)]
    import pytest
    with pytest.raises(ValueError,match='Missing directed force'):
        calc.prediction_plan({'axial':dict(state=1)},[('train',0)])
    with pytest.raises(ValueError,match='training frames'):
        calc.prediction_plan({},[('valid',0)])


def test_d3_float32_prediction_accepts_precise_float_reference():
    e = {('train', 0): torch.tensor(0., requires_grad=True),
         ('train', 1): torch.tensor(0., requires_grad=True)}
    ref = {('train', 0): 60000., ('train', 1): 60000.0003}
    loss = compute_d3_loss(dict(plus=1, minus=0, n=1), e, ref, S)
    assert loss.item() == pytest.approx(1., rel=1e-5)
    assert all(torch.isfinite(g) for g in torch.autograd.grad(loss, list(e.values())))


def test_directed_initialization_preserves_reference_gap(tmp_path):
    import json
    from types import SimpleNamespace
    from torchnep_qnep.directed_loss import DirectedLoss

    manifest = dict(frame_ids=dict(train=['a', 'b'], valid=[]),
                    frames={'0': {'case_id': 'a'}, '1': {'case_id': 'b'}},
                    groups={'d3': [dict(id='d', plus=1, minus=0, n=1)]})
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    lambdas = dict.fromkeys(DirectedLoss.terms, 0.)
    lambdas['d3'] = 1.
    (tmp_path / 'cal.json').write_text(json.dumps(dict(status='ready', lambdas=lambdas)))
    cfg = dict(seed=1, scales=S, manifest='manifest.json', calibration='cal.json',
               base_coefficients=dict(ang=1., coop=1., proj=1.))
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    store = SimpleNamespace(n=2, device=torch.device('cpu'), dtype=torch.float32,
                            energy=[60000., 60000.0003], has_energy_flag=[True, True])
    calc = DirectedLoss(tmp_path / 'config.json', SimpleNamespace(stores={'train': store}), 1)
    pred = {('train', i): torch.tensor(0.) for i in range(2)}
    value = compute_d3_loss(manifest['groups']['d3'][0], pred, calc.reference_e, S)
    assert value.item() == pytest.approx(1., rel=1e-5)
