"""Small deterministic checks of the real PESLoss pooling and state logic."""
import copy
import json

import pytest
import torch
import numpy as np

from torchnep_qnep.pes_loss import PESLoss


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mode", [0, 2, 3])
def test_real_qnep_prediction_and_gradients(mode, dtype):
    from torchnep_qnep.data import QNEPDataStore, training_structures
    from torchnep_qnep.model import QNEPModel

    cfg = dict(type_names=["C"], num_types=1, charge_mode=mode,
               cutoff_radial=4., cutoff_angular=3.5, n_max_radial=1,
               n_max_angular=1, basis_size_radial=2, basis_size_angular=2,
               neuron=4, l_max=[2, 2, 0])
    frames = [dict(natoms=2, species=["C", "C"], cell=np.eye(3) * 8,
                   positions=np.array([[0., 0., 0.], [1.4, 0., 0.]]),
                   energy=0., forces=np.zeros((2, 3)), charge=0.)]
    store = QNEPDataStore(training_structures(frames, cfg, "compact"),
                          torch.device("cpu"), dtype, cfg)
    model = QNEPModel(cfg).to(dtype=dtype)
    pes = PESLoss.__new__(PESLoss)
    pes.model, pes.backend, pes.stores = model, "auto", {"train": store}
    batch = store.collate([0])
    energy, forces = pes._predict_batch("train", [0], batch, True)
    direct = model.compute_properties_qnep(
        batch, batch["ktab"], batch["ktab_off"], batch["batch_kidx"],
        batch["batch_koff"], need_forces=True, need_virial=False, backend="auto")
    torch.testing.assert_close(energy["train", 0], direct["Etot"][0])
    torch.testing.assert_close(forces["train", 0], direct["forces"])
    actual = energy["train", 0] + forces["train", 0].square().sum()
    expected = direct["Etot"][0] + direct["forces"].square().sum()
    parameter = model.fitting_nets[0].w0
    torch.testing.assert_close(torch.autograd.grad(actual, parameter)[0],
                               torch.autograd.grad(expected, parameter)[0])


def test_energy_difference_cancellation_and_gradients():
    from torchnep_qnep.pes_loss import energy_difference
    a = torch.tensor([1.e8, 1.], requires_grad=True)
    b = torch.tensor([1.e8, 2.], requires_grad=True)
    assert (a.sum() - b.sum()).item() == 0.
    delta = energy_difference(a, b)
    assert delta.item() == -1
    ga, gb = torch.autograd.grad(delta, (a, b))
    torch.testing.assert_close(ga, torch.ones_like(a))
    torch.testing.assert_close(gb, -torch.ones_like(b))
    assert energy_difference(a, b[:1]).item() == (a.sum() - b[:1].sum()).item()
    assert energy_difference(3., 2.) == 1


@pytest.mark.parametrize("mode", [0, 2, 3])
def test_pairwise_real_eager_prediction(mode):
    from torchnep_qnep.data import QNEPDataStore, training_structures
    from torchnep_qnep.model import QNEPModel
    cfg = dict(type_names=["C"], num_types=1, charge_mode=mode, cutoff_radial=4.,
               cutoff_angular=3.5, n_max_radial=1, n_max_angular=1,
               basis_size_radial=2, basis_size_angular=2, neuron=4, l_max=[2, 2, 0])
    frames = [dict(natoms=2, species=["C", "C"], cell=np.eye(3)*8,
                   positions=np.array([[0., 0., 0.], [1.4, 0., 0.]]),
                   energy=0., forces=np.zeros((2, 3)), charge=0.)]
    store = QNEPDataStore(training_structures(frames, cfg, "compact"), torch.device("cpu"), torch.float32, cfg)
    model = QNEPModel(cfg).float()
    model._centered_reference = True
    pes = PESLoss.__new__(PESLoss)
    pes.model, pes.backend, pes.stores, pes.pairwise_energy = model, "auto", {"train": store}, True
    batch = store.collate([0])
    energy, _ = pes._predict_batch("train", [0], batch, False)
    direct = model.compute_properties_qnep(batch, batch["ktab"], batch["ktab_off"],
        batch["batch_kidx"], batch["batch_koff"], need_forces=False, need_virial=False, backend="auto")
    actual = energy["train", 0].sum()
    torch.testing.assert_close(actual, direct["Etot"][0])
    parameter = model.fitting_nets[0].w0
    torch.testing.assert_close(torch.autograd.grad(actual, parameter)[0],
                               torch.autograd.grad(direct["Etot"][0], parameter)[0])


class Store:
    def __init__(self, energies, dtype=torch.float64):
        self.predicted = energies
        self.n = len(energies)
        self.natoms = [1] * self.n
        self.energy = [0.0] * self.n
        self.has_energy_flag = [True] * self.n
        self.has_forces_flag = [False] * self.n
        self.forces = [torch.zeros((1, 3), dtype=dtype) for _ in energies]
        self.device, self.dtype = torch.device("cpu"), dtype

    def collate(self, ids):
        return {"ids": ids, "values": torch.tensor([self.predicted[i] for i in ids], dtype=self.dtype), "ktab": None, "ktab_off": None, "batch_kidx": None, "batch_koff": None}


class Model(torch.nn.Module):
    def __init__(self, dtype=torch.float64):
        super().__init__()
        self.q_scaler = torch.nn.Parameter(torch.tensor(1.0, dtype=dtype))

    def compute_properties_qnep(self, batch, ktab, ktab_off, batch_kidx, batch_koff, need_forces, need_virial, backend):
        result = {"Etot": batch["values"] * self.q_scaler}
        if need_forces:
            result["forces"] = torch.zeros((len(batch["ids"]), 3), dtype=self.q_scaler.dtype) * self.q_scaler
        return result


def setup_loss(tmp_path, mutate=None, forces=False, dtype=torch.float64):
    groups, energies = [], []
    # Different path populations test averaging paths before pressures.
    for pressure, path, lam, ang, coop in [(0, "a", 0, 1, 0), (0, "a", 1, 1, 1),
            (0, "b", 1, 3, 3), (10, "a", .5, 2, 2), (10, "a", 1, 2, 4)]:
        i = len(energies)
        energies.extend([ang/1000, 0, (ang-coop)/1000, 0])
        groups.append(dict(group_id=f"g{i}", split="train", pressure_GPa=pressure,
                           path_id=path, **{"lambda": lam}, natoms=1, n_ti=1,
                           fixed_60_frame_id=i, fixed_150_frame_id=i+1,
                           state_60_frame_id=i+2, state_150_frame_id=i+3,
                           energy_label_available=True, projection_label_available=False))
    cfg = dict(manifest="pairs.json", sigma_ang=1, sigma_coop=1, sigma_proj=1,
               alpha_ang=.5, alpha_coop=1, alpha_proj=0, low_pressure_sigma_multiplier=2,
               calibration_floor=1, pressure_weights={"0": .5, "10": 2}, seed=9)
    if mutate:
        mutate(groups, cfg)
    (tmp_path / "pairs.json").write_text(json.dumps({"groups": groups}))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    train, valid = Store(energies, dtype), Store(energies, dtype)
    if forces:
        train.has_forces_flag = [True] * train.n
        valid.has_forces_flag = [True] * valid.n
    return PESLoss(path, Model(dtype), train, valid, "auto")


def test_prediction_roles_overlap_gradients_and_reuse(tmp_path):
    loss = setup_loss(tmp_path)
    # Frame 0 is both a fixed reference and a state in another group.
    refs = [("train", 0), ("train", 1), ("train", 2)]
    force_refs = [("train", 0), ("train", 2)]
    calls = []
    original = loss._predict

    def predict(indices, need_force, batch_size=None):
        calls.append((list(indices), need_force))
        return original(indices, need_force, batch_size)

    loss._predict = predict
    energy, force = loss._predict_needed(refs, force_refs)
    value = sum(energy.values()) + sum(f.sum() for f in force.values())
    grad = torch.autograd.grad(value, loss.model.q_scaler)[0]
    baseline_e, baseline_f = original(refs, True)
    baseline = sum(baseline_e.values()) + sum(baseline_f[r].sum() for r in force_refs)
    baseline_grad = torch.autograd.grad(baseline, loss.model.q_scaler)[0]
    assert value == baseline
    assert grad == baseline_grad
    assert calls == [(force_refs, True), ([refs[1]], False)]
    calls.clear()
    loss._predict_needed(refs, force_refs, predictions=(energy, force))
    assert calls == []


def test_pressure_path_lambda_normalization_and_zero_alpha(tmp_path):
    loss = setup_loss(tmp_path)
    # 0 GPa sigma is doubled; λ=0 is excluded from cooperative mean.
    assert loss.calibrate_components() == pytest.approx({"ang": 3.45, "coop": 8.25, "proj": 0})
    assert sum(len(gs) for paths in loss.pools["train", "coop"].values() for gs in paths.values()) == 4
    sampled = loss.sample_losses()
    assert sampled["proj"].item() == 0
    assert not loss.pools["train", "proj"]
    assert not any(k.startswith("proj:") for k in loss.sample_counts)


@pytest.mark.parametrize("mutate, message", [
    (lambda g, c: g[0].update({"lambda": .375}), "Held-out lambda"),
    (lambda g, c: g[0].update({"lambda": .875}), "Held-out lambda"),
    (lambda g, c: g[0].update(state_60_split="valid"), "references validation"),
    (lambda g, c: g[0].update(projection_label_available=True), "Missing force"),
])
def test_rejects_leakage_and_claimed_missing_force(tmp_path, mutate, message):
    with pytest.raises(ValueError, match=message):
        setup_loss(tmp_path, mutate)


def test_rejects_claimed_missing_energy(tmp_path):
    loss = setup_loss(tmp_path)
    loss.stores["train"].has_energy_flag[0] = False
    with pytest.raises(ValueError, match="Missing energy"):
        loss._validate(loss.groups[0])


def test_frozen_coefficients_and_sampling_state_resume(tmp_path):
    loss = setup_loss(tmp_path)
    components = loss.calibrate_components()
    assert loss.set_coefficients(2.0, components) == pytest.approx(
        {"ang": 1/3.45, "coop": 2/8.25, "proj": 0})
    with pytest.raises(RuntimeError, match="frozen"):
        loss.set_coefficients(2, components)
    loss.sample_losses()
    state = copy.deepcopy(loss.state_dict())
    expected = [{k: float(v.detach()) for k, v in loss.sample_losses().items()} for _ in range(5)]
    counts = dict(loss.sample_counts)
    restored = setup_loss(tmp_path)
    restored.load_state_dict(state)
    actual = [{k: float(v.detach()) for k, v in restored.sample_losses().items()} for _ in range(5)]
    assert actual == expected
    assert dict(restored.sample_counts) == counts
    assert restored.coefficients == loss.coefficients


@pytest.mark.parametrize("key,value", [
    ("difference_dtype", "float32"), ("ramp_steps", -1),
    ("low_pressure_sigma_multiplier", float("nan")),
    ("calibration_floor", float("inf")), ("groups_per_step", 0),
])
def test_invalid_configuration(tmp_path, key, value):
    with pytest.raises(ValueError):
        setup_loss(tmp_path, lambda g, c: c.update({key: value}))


@pytest.mark.parametrize("case", ["P10_t45_l0500", "P10_V_sc_01"])
def test_rejects_heldout_cases(tmp_path, case):
    with pytest.raises(ValueError, match="Held-out case"):
        setup_loss(tmp_path, lambda g, c: g[0].update(state_60_case_id=case))


def test_projection_only_evaluation(tmp_path):
    def change(groups, cfg):
        groups[0].update(energy_label_available=False, projection_label_available=True,
                         displacement_template_60=[[1, 0, 0]],
                         displacement_template_150=[[0, 1, 0]])
    loss = setup_loss(tmp_path, change, forces=True)
    train, valid = loss.stores["train"], loss.stores["valid"]
    for _, idx in loss._refs(loss.groups[0]):
        train.energy[idx] = None
        train.has_energy_flag[idx] = False
    loss = PESLoss(tmp_path / "config.json", Model(), train, valid, "auto")
    result = loss.evaluate("train")
    row = next(row for row in result["metrics"] if row["group_id"] == loss.groups[0]["group_id"])
    assert set(row["pred"]) == {"proj"}
    assert result["losses"]["proj"] == 0


def test_checkpoint_manifest_identity_and_legacy(tmp_path):
    loss = setup_loss(tmp_path)
    state = loss.state_dict()
    legacy = dict(state)
    del legacy["manifest_identity"]
    loss.load_state_dict(legacy)
    loss.groups[0]["fixed_60_frame_id"] += 1
    with pytest.raises(ValueError, match="manifest differs"):
        loss.load_state_dict(state)


def test_species_projection_does_not_cancel():
    loss = PESLoss.__new__(PESLoss)
    loss.config = {"sigma_proj": 0.2}
    group = {"pressure_GPa": 10}
    ba = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    sulfur = torch.tensor(-0.3, dtype=torch.float64, requires_grad=True)
    pred = {"proj": ba + sulfur, "proj_Ba": ba, "proj_S": sulfur}
    ref = {k: 0.0 for k in pred}
    loss.projection_mode = "total"
    assert loss._term_loss(group, "proj", pred, ref).item() == 0.0
    loss.projection_mode = "species_mean"
    value = loss._term_loss(group, "proj", pred, ref)
    assert value.item() == pytest.approx(2.25)
    gradients = torch.autograd.grad(value, (ba, sulfur))
    assert all(g.item() != 0 for g in gradients)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_all_pes_terms_follow_store_dtype(tmp_path, dtype):
    def change(groups, cfg):
        groups[0].update(projection_label_available=True,
                         displacement_template_60=[[1, 0, 0]],
                         displacement_template_150=[[0, 1, 0]])
        cfg["alpha_proj"] = 1
    pes = setup_loss(tmp_path, change, forces=True, dtype=dtype)
    group = pes.groups[0]
    refs = pes._refs(group)
    energy = {ref: torch.tensor(v, dtype=dtype, requires_grad=True)
              for ref, v in zip(refs, [.001, .002, .003, .004])}
    force = {ref: torch.tensor([[v, v * 2, 0.]], dtype=dtype, requires_grad=True)
             for ref, v in zip(refs[2:], [.1, .2])}
    losses = pes.losses_from_predictions({"ang": [group], "coop": [group], "proj": [group]}, energy, force)
    assert all(value.dtype == dtype and torch.isfinite(value) for value in losses.values())
    assert pes._reference_proj[group["group_id"]].dtype == dtype
    grads = torch.autograd.grad(sum(losses.values()), list(energy.values()) + list(force.values()), allow_unused=True)
    assert all(g is not None and g.dtype == dtype and torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("dtype,name", [(torch.float32, "float32"), (torch.float64, "float64")])
def test_difference_dtype_tracks_store(tmp_path, dtype, name):
    loss = setup_loss(tmp_path, lambda g, c: c.update(difference_dtype=name), dtype=dtype)
    assert loss.stores["train"].dtype == dtype
    other = "float64" if name == "float32" else "float32"
    with pytest.raises(ValueError, match="difference_dtype"):
        setup_loss(tmp_path, lambda g, c: c.update(difference_dtype=other), dtype=dtype)
    with pytest.raises(ValueError, match="difference_dtype"):
        setup_loss(tmp_path, lambda g, c: c.update(difference_dtype="float16"), dtype=dtype)


def test_reference_energy_cache_handles_missing_labels(tmp_path):
    existing = setup_loss(tmp_path, dtype=torch.float32)
    train, valid = existing.stores["train"], existing.stores["valid"]
    train.energy.append(None)
    train.has_energy_flag.append(False)
    train.n += 1
    loss = PESLoss(tmp_path / "config.json", Model(torch.float32), train, valid, "auto")
    assert loss._reference_energy_diffs[loss.groups[0]["group_id"]]["uang"].dtype == torch.float32


def test_large_reference_baseline_preserves_pes_gaps(tmp_path):
    original = setup_loss(tmp_path, dtype=torch.float32)
    train, valid = original.stores["train"], original.stores["valid"]
    train.energy[:4] = [60000.001, 60000.0, 60000.0004, 60000.0001]
    loss = PESLoss(tmp_path / "config.json", Model(torch.float32), train, valid, "auto")
    group = loss.groups[0]
    energies = {ref: torch.tensor(0., dtype=torch.float32) for ref in loss._refs(group)}
    pred, ref = loss._from_predictions(group, energies, {})
    assert ref["uang"].item() == pytest.approx(1., abs=1e-5)
    assert ref["coop"].item() == pytest.approx(.7, abs=1e-5)
    losses = loss.losses_from_predictions({"ang": [group], "coop": [group]}, energies, {})
    assert losses["ang"].item() == pytest.approx(.25, abs=1e-5)
    assert losses["coop"].item() == pytest.approx(.1225, abs=1e-5)


def test_selected_losses_matches_evaluate_and_skips_forces(tmp_path):
    def change(groups, cfg):
        groups[0].update(projection_label_available=True,
                         displacement_template_60=[[1, 0, 0]],
                         displacement_template_150=[[0, 1, 0]])
        cfg["alpha_proj"] = 1
    loss = setup_loss(tmp_path, change, forces=True)
    expected = loss.evaluate("train")["losses"]
    calls = []
    original = loss._predict
    def predict(refs, need_force, batch_size=None):
        calls.append((list(refs), need_force, batch_size))
        return original(refs, need_force, batch_size)
    loss._predict = predict
    result = loss.selected_losses("train", ["ang", "coop"])
    assert result == pytest.approx({k: expected[k] for k in result})
    assert calls and not any(force for _, force, _ in calls)
    calls.clear()
    result = loss.selected_losses("train", ["proj"])
    assert result["proj"] == pytest.approx(expected["proj"])
    assert calls and all(force for _, force, _ in calls)
    assert all(size == 4 for _, _, size in calls)


def test_selected_losses_missing_pool(tmp_path):
    loss = setup_loss(tmp_path)
    assert loss.selected_losses("train", ["proj"]) == {"proj": None}


def test_paired_ang_cancels_atomic_errors_and_weighted_loss(tmp_path):
    pes = setup_loss(tmp_path, dtype=torch.float32)
    group = pes.groups[0]
    refs = pes._refs(group)
    energies = {r: torch.tensor([0., 0.]) for r in refs}
    energies[refs[0]] = torch.tensor([1., -1.], requires_grad=True)
    value = pes.losses_from_predictions({"ang": [group]}, energies, {})["ang"]
    scalar = {r: v.sum() for r, v in energies.items()}
    expected = pes.losses_from_predictions({"ang": [group]}, scalar, {})["ang"]
    assert value.ndim == 0
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(3.5 * value, 3.5 * expected)
    torch.testing.assert_close(torch.autograd.grad(value, energies[refs[0]])[0],
                               torch.autograd.grad(expected, energies[refs[0]])[0])
