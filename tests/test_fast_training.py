"""Parity of the cached training path with TorchNEP on unrelated geometries."""

import numpy as np
import pytest
import torch

from torchnep.train import preprocess_structures
from torchnep_qnep.data import QNEPDataStore, training_structures
from torchnep_qnep.fast import StepGraph, ValidationGraph, evaluate, objective, prepare
from torchnep_qnep.model import QNEPModel
from torchnep_qnep.predict import _write_rows
from torchnep_qnep.train import _evaluate


def config(mode):
    return dict(
        type_names=["C", "Li", "O"],
        num_types=3,
        charge_mode=mode,
        cutoff_radial=4.0,
        cutoff_angular=3.5,
        cutoff_radial_per_type=[4.0, 3.9, 3.8],
        cutoff_angular_per_type=[3.5, 3.3, 3.4],
        n_max_radial=4,
        n_max_angular=3,
        basis_size_radial=5,
        basis_size_angular=2,
        neuron=13,
        charge_init=0.8,
        l_max=[4, 2, 0, 1, 1, 1, 1] if mode == 2 else [2, 2, 0],
    )


def frames(virial=True):
    rng = np.random.default_rng(16)
    data = []
    for i, n in enumerate((29, 19, 51, 35, 18)):
        cell = np.array([[7.0, 0.0, 0.0], [1.6, 8.7, 0.0], [1.0, -1.3, 7.3]])
        if i % 2:
            cell = np.eye(3) * 8
        species = rng.choice(["Li", "C", "O"][: 2 if i == 0 else 3], n).tolist()
        s = dict(
            natoms=n,
            species=species,
            cell=cell,
            positions=rng.uniform(-0.3, 1.4, (n, 3)) @ cell,
            energy=float(rng.random()),
            forces=rng.normal(size=(n, 3)),
            weight=0.5 + i,
        )
        if virial:
            s["virial"] = rng.normal(size=9)
        data.append(s)
    return data


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_streaming_species_layout_uses_frame_order():
    from torchnep_qnep.fast import Geometry, batch_runner

    cfg = config(0)
    data = frames()[:2]
    data[1] = dict(data[0], species=list(reversed(data[0]["species"])))
    structs = training_structures(data, cfg, "compact")
    store = QNEPDataStore(structs, torch.device("cuda"), torch.float32, cfg, neighbor_mode="compact")
    model = QNEPModel(cfg).cuda()
    cached = Geometry(model, store)
    runner = batch_runner(model, store, 2, cached)
    indices = np.array([1, 0])
    batch = store.collate(indices.tolist())
    dynamic = runner.for_batch(store, indices, batch)
    expected = cached.for_batch(store, indices, batch)
    expected._species_layout(len(indices))
    assert runner is not cached
    assert not torch.equal(dynamic.type_ids[0], dynamic.type_ids[1])
    for name in ("members", "offsets", "tiles"):
        torch.testing.assert_close(getattr(dynamic.rad, name), getattr(expected.rad, name))


def test_prediction_text_matches_savetxt(tmp_path):
    rng = np.random.default_rng(42)
    for shape in ((4157,), (4157, 6)):
        data = rng.standard_normal(shape).astype(np.float32)
        np.savetxt(tmp_path / "expected", data, fmt="%.10f")
        _write_rows(tmp_path / "actual", data)
        assert (tmp_path / "actual").read_bytes() == (tmp_path / "expected").read_bytes()


def test_compact_neighbors_match_torchnep():
    cfg, data = config(2), frames()
    ref = preprocess_structures(data, cfg, np.float64, mode="compact", n_workers=1)
    got = training_structures(data, cfg, "compact")
    for a, b in zip(ref, got):
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_missing_bindings_falls_back_to_streaming(tmp_path, monkeypatch):
    from torchnep_qnep.train import train_qnep

    def unavailable(*args):
        raise ImportError("CUDA bindings unavailable")

    monkeypatch.setattr("torchnep_qnep.fast.precompile", unavailable)
    cfg = tmp_path / "nep.in"
    cfg.write_text(
        "type 3 C Li O\nmodel qnep3\ncutoff 4 3.5\nn_max 3 2\n"
        "basis_size 3 2\nl_max 2 2 0\nneuron 12\nbatch 2\nepoch 1\n"
    )
    data = tmp_path / "train.xyz"
    with data.open("w") as f:
        for s in frames(virial=False)[:3]:
            cell = " ".join(map(str, s["cell"].flat))
            print(s["natoms"], file=f)
            print(
                f'Lattice="{cell}" Properties=species:S:1:pos:R:3:forces:R:3 '
                f'energy={s["energy"]} pbc="T T T"',
                file=f,
            )
            for name, pos, force in zip(s["species"], s["positions"], s["forces"]):
                print(name, *pos, *force, file=f)
    result = train_qnep(str(cfg), str(data), output_dir=str(tmp_path / "out"), run_seed=123)
    assert result["accelerator"] == "eager"
    assert np.isfinite(result["loss"])
    with pytest.raises(ImportError, match="bindings unavailable"):
        train_qnep(str(cfg), str(data), output_dir=str(tmp_path / "required"), accelerator="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode, fused", [(2, False), (3, True), (2, True), (0, True), (0, False)])
def test_cached_properties_gradients_and_replay(mode, fused):
    pytest.importorskip("cuda.bindings.nvrtc")
    torch.manual_seed(7)
    dev = torch.device("cuda")
    cfg = config(mode)
    if fused and mode == 2:
        # Exercise multiple warps of neurons, descriptors wider than 32,
        # and a harmonic count that is not a multiple of the warp size.
        cfg.update(neuron=75, n_max_angular=6, l_max=[5, 2, 0, 1, 1, 1, 1])
    structs = training_structures(frames(virial=mode == 2 or (mode == 0 and fused)), cfg, "compact")
    for i, s in enumerate(structs):
        s["charge"] = 0.1 * i
    store = QNEPDataStore(structs, dev, torch.float32, cfg)
    model = QNEPModel(cfg).to(dev).float()
    model.q_scaler.fill_(0.3)
    model.energy_reference.copy_(torch.tensor([1.0, 0.4, -0.7]))
    cache, _ = prepare(model, store, None, 4)
    indices = [4, 1, 0]
    params = [p for p in model.parameters() if p.requires_grad]
    tw = torch.tensor([1.0, 3.0, 1.5], device=dev)
    weights = dict(lambda_e=1.0, lambda_f=0.4, lambda_v=0.8, lambda_q=0.1)
    with pytest.raises(ValueError, match="type_weight"):
        evaluate(cache, 4, weights, tw[:1])
    expected = _evaluate(
        model, store, 4, list(range(store.n)), dict(cfg, type_weight=tw.tolist()), weights
    )
    assert evaluate(cache, 4, weights, tw) == pytest.approx(expected, rel=2e-5, abs=1e-6)
    # Release the eager graph on the default stream before CUDA capture.
    _check_gradients(model, store, cache, indices, dev, params, tw, weights)
    # Frames 2 and 3 span multiple 32-atom tiles. Check both orientations
    # of the skew-symmetric forces, including a partial diagonal tile.
    _check_gradients(model, store, cache, [2, 0, 3], dev, params, tw, weights)
    trainable = [p for p in params if p is not model.b1]
    optim = torch.optim.AdamW(trainable, lr=0.001, fused=fused)
    shadow = [p.detach().clone().requires_grad_() for p in trainable]
    reference = torch.optim.AdamW(shadow, lr=0.001, fused=fused)
    graph = StepGraph(cache, 4, weights, tw, 0.0, optim=optim)
    validate = ValidationGraph(cache, 4, weights, tw)
    for order in (indices, [3, 0, 4, 2]):
        fresh = torch.tensor(order, device=dev, dtype=torch.int32)
        # A live eager loss on the default stream would retain AccumulateGrad
        # nodes across the next side-stream capture.
        with torch.no_grad():
            _, target = objective(
                cache, fresh, torch.ones_like(fresh, dtype=torch.float), weights, tw
            )
        totals, bad = graph.epoch([np.asarray(order)], optim)
        assert not bad
        for p, q in zip(trainable, shadow):
            q.grad = p.grad.clone()
        reference.step()
        for p, q in zip(trainable, shadow):
            torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(optim.state[p]["step"], reference.state[q]["step"])
            for state in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(optim.state[p][state], reference.state[q][state])

        optim.param_groups[0]["lr"] = reference.param_groups[0]["lr"] = 0.0002
        torch.testing.assert_close(torch.stack(list(totals.values())), target, atol=1e-5, rtol=2e-5)
        changed = dict(weights, lambda_f=0.25)
        expected = evaluate(cache, 4, changed, tw)
        assert validate(changed) == pytest.approx(expected, rel=2e-5, abs=1e-6)

    # Compare multiple replays (including the partial final row) to the
    # eager statistics at frozen weights, then repeat with a longer plan.
    if mode == 0 and fused:
        optim.param_groups[0]["lr"] = 0.0
        for order in ([2, 0, 4, 1, 3], [3, 0, 1, 4, 1, 2, 3, 2, 4, 0]):
            with torch.no_grad():
                rows = []
                for i in range(0, len(order), 4):
                    ids = torch.tensor(order[i : i + 4], device=dev, dtype=torch.int32)
                    _, stats = objective(
                        cache, ids, torch.ones_like(ids, dtype=torch.float), weights, tw
                    )
                    rows.append(stats)
            totals, bad = graph.epoch(np.asarray(order), optim)
            assert not bad
            torch.testing.assert_close(
                torch.stack(list(totals.values())), sum(rows), atol=1e-5, rtol=2e-5
            )
        optim.param_groups[0]["lr"] = 0.0002

    # The bias is solved outside gradient training.
    del graph
    graph = StepGraph(cache, 2, changed, tw, 0.1, warmup=False, optim=optim)
    assert model.b1.grad is None
    _, bad = graph.epoch([np.asarray([1, 2])], optim)
    assert not bad
    assert torch.stack([p.grad.norm() for p in params]).norm() <= 0.10001
    before = [p.detach().clone() for p in params]
    steps = [optim.state[p]["step"].clone() for p in trainable]
    cache.targets["forces"][0, 0, 0] = torch.nan
    _, bad = graph.epoch([np.asarray([0])], optim)
    assert bad == 1
    for p, step in zip(trainable, steps):
        torch.testing.assert_close(optim.state[p]["step"], step)
    for p, original in zip(params, before):
        torch.testing.assert_close(p, original, rtol=0, atol=0)


def _check_gradients(model, store, cache, indices, dev, params, tw, weights):
    ids = torch.tensor(indices, device=dev, dtype=torch.int32)
    batch = store.collate(indices)
    ref = model.compute_properties_qnep(
        batch, batch["ktab"], batch["ktab_off"], None, batch["batch_koff"], True, store.has_virial
    )
    got = cache.forward(ids, virial=store.has_virial)
    mask = cache.mask[ids.long()]
    vs = None
    if store.has_virial:
        vs = (
            ref["Etot"].new_zeros(len(indices), 9).index_add_(0, batch["struct_idx"], ref["virial"])
        )
        ref["v_sys"] = vs
    for name in ("Etot", "E_elec", "forces", "q", "descriptors", "v_sys"):
        if name == "v_sys" and vs is None:
            continue
        result = got[name][mask] if name in ("forces", "q", "descriptors") else got[name]
        torch.testing.assert_close(result, ref[name], atol=5e-6, rtol=2e-5)
    na, fw = batch["natoms"], batch["weight"]
    de = ref["Etot"] / na - batch["energy"] / na
    df = (ref["forces"] - batch["forces"]) * tw[batch["atom_types"]][:, None]
    q = torch.zeros_like(na).index_add_(0, batch["struct_idx"], ref["q"])
    loss = (fw * de.square()).mean() + 0.4 * (df.square() * fw[batch["struct_idx"]][:, None]).mean()
    loss += 0.1 * ((q - batch["charge"]) / na).square().mean()
    if vs is not None:
        dv = (vs - batch["virial"])[:, [0, 4, 8, 1, 5, 6]] / na[:, None]
        loss += 0.8 * (fw[:, None] * dv.square()).mean()
    expected = torch.autograd.grad(loss, params)

    # Last padded frame must contribute neither statistics nor gradients.
    padded = torch.tensor(indices + [2], device=dev, dtype=torch.int32)
    active = torch.tensor([1.0, 1.0, 1.0, 0.0], device=dev)
    fast_loss, stats = objective(cache, padded, active, weights, tw)
    torch.testing.assert_close(fast_loss, loss, rtol=2e-5, atol=1e-6)
    for grad, target in zip(torch.autograd.grad(fast_loss, params), expected):
        torch.testing.assert_close(grad, target, atol=2e-6, rtol=5e-5)

    # The packed path writes gradients directly to optimizer storage. Check
    # every trainable parameter before clipping or any AdamW update.
    from torchnep_qnep.pipeline import PackedStep

    step = PackedStep(cache, weights, tw)
    model.zero_grad(set_to_none=True)
    actual = step(padded, active)
    torch.testing.assert_close(actual, stats, rtol=2e-5, atol=1e-5)
    for param, target in zip(params, expected):
        torch.testing.assert_close(param.grad, target, atol=2e-6, rtol=5e-5)
    model.zero_grad(set_to_none=True)


def test_geometry_ranges_cover_dense_and_sparse_frames():
    from types import SimpleNamespace
    from torchnep_qnep.fast import _geometry_ranges

    store = SimpleNamespace(
        n=6,
        _nat=np.array([50, 50, 50, 50, 50, 50]),
        _nrad=np.array([1, 200000, 60000, 70000, 1000, 1000]),
        _nang=np.array([1, 80000, 30000, 35000, 1000, 1000]),
    )
    assert list(_geometry_ranges(store)) == [(0, 1), (1, 2), (2, 4), (4, 6)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", [0, 3])
def test_export_graph_preserves_order_and_tail(mode):
    pytest.importorskip("cuda.bindings.nvrtc")
    torch.manual_seed(77)
    cfg = config(mode)
    cfg.update(l_max=[4, 2, 0], n_max_angular=6)
    dev = torch.device("cuda")
    data = training_structures(frames(virial=mode == 0), cfg, "compact")
    samples = [dict(data[i % len(data)]) for i in range(129)]
    store = QNEPDataStore(samples, dev, torch.float32, cfg)
    model = QNEPModel(cfg).to(dev).float()
    model.q_scaler.fill_(0.3)
    cache, _ = prepare(model, store, None, 4)
    weights = dict(lambda_e=1.0, lambda_f=1.0, lambda_v=0.1, lambda_q=0.1)
    expected = evaluate(cache, 4, weights, None)
    outputs = []
    actual = evaluate(cache, 4, weights, None, outputs=outputs)
    assert actual == pytest.approx(expected, rel=2e-5, abs=1e-6)
    assert len(outputs) == 33 and outputs[-1][0].shape == (1,)
    with torch.no_grad():
        for i in [0, 1, 31, 32]:
            idx = torch.arange(i * 4, min(i * 4 + 4, store.n), device=dev)
            ref = cache.forward(idx, virial=store.has_virial)
            for column, key in zip(outputs[i], ("Etot", "q", "forces", "v_sys")):
                torch.testing.assert_close(column, ref[key], rtol=2e-5, atol=1e-5)


def test_edge_index_handles_periodic_self_images():
    from types import SimpleNamespace
    from torchnep_qnep.fast import _EdgeIndex

    # Every occurrence is a distinct image even if the endpoints match.
    pairs = SimpleNamespace(
        starts=torch.tensor([0, 0, 3, 5], dtype=torch.int32),
        offset=np.array([0, 0, 3, 5]),
        stride=5,
        pair=torch.tensor([[0, 0, 1, 0, 0], [1, 1, 1, 0, 1]], dtype=torch.int32),
    )
    edges = _EdgeIndex(pairs, 3, 3)
    edges.fill(pairs, torch.empty(0, dtype=torch.long), 0, 1)
    edges.fill(pairs, torch.tensor([0, 0, 0, 1, 1]), 1, 3)
    assert edges.rows.tolist() == [[0, 0, 0, 0], [0, 2, 6, 6], [0, 3, 4, 4]]
    assert edges.index.tolist() == [0, 1, 2, ~0, ~1, ~2, 0, 1, ~0, ~1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_large_center_graph_gradients():
    pytest.importorskip("cuda.bindings.nvrtc")
    torch.manual_seed(121)
    dev = torch.device("cuda")
    cfg = config(0)
    cfg.update(l_max=[4, 2, 0], n_max_angular=6, basis_size_angular=6, neuron=30)
    # Force multiple neighbor tiles, more than eight warps of atoms
    # and empty rows on a partially filled final step.
    data = frames()
    rng = np.random.default_rng(42)
    for i, n in [(0, 271), (1, 387)]:
        data[i].update(
            natoms=n,
            positions=rng.random((n, 3)) @ data[i]["cell"],
            species=rng.choice(cfg["type_names"], n).tolist(),
            forces=rng.normal(size=(n, 3)),
        )
    structs = training_structures(data, cfg, "compact")
    store = QNEPDataStore(structs, dev, torch.float32, cfg)
    model = QNEPModel(cfg).to(dev).float()
    model.q_scaler.fill_(0.1)
    cache, _ = prepare(model, store, None, 4)
    assert cache.ang.rows.diff().max().item() > 32
    tw = torch.tensor([1.0, 3.0, 1.5], device=dev)
    weights = dict(lambda_e=1.0, lambda_f=0.4, lambda_v=0.8, lambda_q=0.1)
    params = [p for p in model.parameters() if p.requires_grad]
    _check_gradients(model, store, cache, [0, 1, 4], dev, params, tw, weights)


def test_cuda_compile_cache(tmp_path, monkeypatch):
    pytest.importorskip("cuda.bindings.nvrtc")
    from torchnep_qnep import kernels

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("TORCHNEP_CUDA_CACHE", raising=False)
    monkeypatch.setattr(kernels.driver, "cuDriverGetVersion", lambda: (0, 12000))
    monkeypatch.setattr(kernels.nvrtc, "nvrtcVersion", lambda: (0, 12, 8))
    # Exercise persistent lookup without loading a real module or using a GPU.
    calls = []

    def make_program(*args):
        calls.append(args[0])
        return (0, 1)

    nvrtc = kernels.nvrtc
    monkeypatch.setattr(nvrtc, "nvrtcCreateProgram", make_program)
    monkeypatch.setattr(nvrtc, "nvrtcCompileProgram", lambda *args: (0,))
    monkeypatch.setattr(nvrtc, "nvrtcGetCUBINSize", lambda *args: (0, 4))
    monkeypatch.setattr(nvrtc, "nvrtcGetCUBIN", lambda *args: (0,))
    monkeypatch.setattr(nvrtc, "nvrtcDestroyProgram", lambda *args: (0,))

    compile_once = kernels._compile.__wrapped__
    config = ("70", (("A", 3),), "example")
    assert compile_once(*config) == compile_once(*config)
    assert len(calls) == 1
    cache = next(tmp_path.rglob("*.cubin"))
    cache.write_bytes(b"partial")
    compile_once(*config)
    compile_once("70", (("A", 4),), "example")
    compile_once("70", (("A", 3),), "updated")
    compile_once("80", *config[1:])
    assert len(calls) == 5
    monkeypatch.setenv("TORCHNEP_CUDA_CACHE", "0")
    compile_once(*config)
    assert len(calls) == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("channels, neurons, mode", [(7, 30, 0), (9, 40, 0), (7, 30, 3)])
def test_zbl_pair_tables(channels, neurons, mode):
    pytest.importorskip("cuda.bindings.nvrtc")
    dev = torch.device("cuda")
    torch.manual_seed(99)
    cfg = config(mode)
    cfg.update(
        zbl=2.5,
        typewise_cutoff_zbl_factor=0.7 if mode else None,
        n_max_angular=channels - 1,
        l_max=[4, 2, 0],
        basis_size_angular=7,
        neuron=neurons,
    )
    data = frames()
    for s in data:
        # Keep the closest contacts inside the ZBL interval but away
        # from the singularity at zero separation.
        lattice = np.stack(np.meshgrid(*([np.arange(4)] * 3)), axis=-1).reshape(-1, 3)
        s["positions"] = lattice[: s["natoms"]] * (1.35 if mode else 1.65)
    structs = training_structures(data, cfg, "compact")
    store = QNEPDataStore(structs, dev, torch.float32, cfg)
    model = QNEPModel(cfg).to(dev).float()
    model.q_scaler.fill_(0.1)
    cache, _ = prepare(model, store, None, 4)
    assert cache.zbl.abs().max().item() > 0
    assert (cache.ang.edges is not None) == (channels <= 8)
    tw = torch.tensor([1.0, 3.0, 1.5], device=dev)
    weights = dict(lambda_e=1.0, lambda_f=0.4, lambda_v=0.8, lambda_q=0.1)
    params = [p for p in model.parameters() if p.requires_grad]
    _check_gradients(model, store, cache, [2, 1, 4], dev, params, tw, weights)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_energy_residual_subtracts_before_normalizing():
    from torchnep_qnep.pipeline import PackedStep

    pytest.importorskip("cuda.bindings.nvrtc")
    torch.manual_seed(7)
    cfg = config(0)
    structs = training_structures(frames(virial=False)[:1], cfg, "compact")
    store = QNEPDataStore(structs, torch.device("cuda"), torch.float32, cfg)
    model = QNEPModel(cfg).cuda()
    cache, _ = prepare(model, store, None, 1)
    ids = torch.tensor([0], device="cuda", dtype=torch.int32)
    active = torch.ones(1, device="cuda")
    weights = dict(lambda_e=1.0, lambda_f=0.0, lambda_v=0.0, lambda_q=0.0)
    with torch.no_grad():
        pred = cache.forward(ids, virial=False)["Etot"].clone()
        cache.targets["energy"][0] = torch.nextafter(pred[0], torch.full_like(pred[0], float("inf")))
    expected = cache.targets["weight"][0] * ((pred - cache.targets["energy"][0]) / cache.nat[0]).square().squeeze()
    outputs = []
    loss, stats = objective(cache, ids, active, weights, None, outputs=outputs)
    torch.testing.assert_close(stats[0], expected, rtol=1e-5, atol=0)
    grad = torch.autograd.grad(loss, outputs[0][0])[0]
    expected_grad = 2 * cache.targets["weight"][0] * (pred - cache.targets["energy"][0]) / cache.nat[0] / cache.nat[0]
    torch.testing.assert_close(grad, expected_grad, rtol=1e-5, atol=0)
    packed = PackedStep(cache, weights, None)
    torch.testing.assert_close(packed(ids, active)[0], expected, rtol=1e-5, atol=0)
