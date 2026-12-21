"""Ordinary NEP training, charge labels and optional GPUMD integration."""

import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from torchnep_qnep import QNEPModel, load_qnep_txt, parse_qnep_in, predict_qnep, train_qnep
from torchnep.model import NEPModel
from torchnep_qnep.data import read_qnep_xyz, training_structures
from torchnep_qnep.data import _extract_charge


def test_charge_header_validation():
    assert _extract_charge('net_charge=3') == 0
    assert _extract_charge('net_charge=3 charge="-1.5"') == -1.5
    for value in ('', 'nan', 'inf', 'bad'):
        with pytest.raises(ValueError):
            _extract_charge('charge=' + value)


def test_legacy_nep_roundtrip(inputs, tmp_path):
    cfg = parse_qnep_in(str(inputs[0]))
    cfg["zbl"] = None
    cfg["zbl_flexible"] = None
    cfg["typewise_cutoff_zbl_factor"] = None
    original = NEPModel(cfg)
    path = tmp_path / "nep.txt"
    original.save_nep_txt(str(path), 100, 100)
    loaded = load_qnep_txt(str(path))
    for name, value in original.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value)
    assert torch.count_nonzero(loaded.energy_reference) == 0


@pytest.mark.parametrize("legacy,mode", [(True, 0), (False, 0), (False, 2), (False, 3)])
def test_load_preserves_double_precision(inputs, tmp_path, legacy, mode):
    cfg = parse_qnep_in(str(inputs[0]))
    cfg.update(charge_mode=mode, zbl=None, zbl_flexible=None,
               typewise_cutoff_zbl_factor=None)
    model = QNEPModel(cfg).double()
    value = 0.123456789
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if not name.endswith("._anchor"):  # Ewald device placeholder, absent from the potential
                parameter.fill_(value)
        model.q_scaler.fill_(value)
        model.energy_reference.fill_(0 if legacy else value)
    path = tmp_path / "precise.txt"
    if legacy:
        model.save_nep_txt(str(path), 100, 100)
    else:
        model.save_qnep_txt(str(path), 100, 100)
    restored = load_qnep_txt(str(path), dtype=torch.float64)
    for name, original in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], original, rtol=0, atol=1e-12)
    assert load_qnep_txt(str(path)).q_scaler.dtype == torch.float32


def test_two_field_l_max(inputs):
    path = inputs[0]
    path.write_text(INPUT.replace("l_max 4 2 0", "l_max 4 1"))
    assert parse_qnep_in(str(path))["l_max"] == [4, 2, 0]

INPUT = """type 2 Si O
model nep
cutoff 5 4
l_max 4 2 0
batch 4
lr 0.001
stage2 0
epoch 2
"""


@pytest.fixture
def inputs(tmp_path):
    cfg = tmp_path / "nep.in"
    cfg.write_text(INPUT)
    xyz = tmp_path / "data.xyz"
    xyz.write_text("".join(
        f'4\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3:forces:R:3 '
        f'energy={-8 + i / 10} pbc="T T T" charge=1\n'
        f'Si 4 4 4 0 0 0\nO {5.4 + i / 50} 4 4 1 0 0\n'
        'O 4 5.4 4 -1 0 0\nSi 5 5 5 0 0 0\n' for i in range(8)))
    return cfg, xyz


@pytest.mark.parametrize("setting, mode", [
    ("model nep", 0), ("model nep4", 0), ("", 0), ("charge_mode 0", 0),
    ("model qnep2", 2), ("model qnep3", 3), ("lambda_q 0.1", 3)])
def test_dispatch(inputs, setting, mode):
    path, _ = inputs
    path.write_text(INPUT.replace("model nep", setting))
    cfg = parse_qnep_in(path)
    assert cfg["zbl"] == 2.5
    assert cfg["typewise_cutoff_zbl_factor"] == 0.7
    assert not cfg["_explicit"].intersection({"zbl", "typewise_cutoff_zbl_factor"})
    assert cfg["charge_mode"] == mode
    assert cfg["lambda_q"] == (0.1 if mode else 0)


def test_charge_labels(inputs):
    path, data = inputs
    path.write_text(INPUT + "lambda_q 0.1\n")
    with pytest.raises(ValueError, match="lambda_q"):
        parse_qnep_in(path)
    path.write_text(INPUT.replace("model nep", "model qnep3"))
    cfg = parse_qnep_in(path)
    for mode in ("compact", "on_the_fly"):
        frames = training_structures(read_qnep_xyz(data), cfg, mode)
        assert [f["charge"] for f in frames] == [1.] * 8


def test_plain_layout_and_prediction(inputs, tmp_path):
    path, xyz = inputs
    cfg = parse_qnep_in(path)
    model = QNEPModel(cfg)
    assert not hasattr(model, "ewald")
    assert not hasattr(model, "sqrt_epsilon_inf")
    assert model.fitting_nets[0].w1.shape == (30,)
    model.energy_reference.copy_(torch.tensor([-1., -2.]))
    file = tmp_path / "model.txt"
    model.save_qnep_txt(file, 64, 32)
    back = load_qnep_txt(file)
    assert back.model_name == "nep"
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, back.state_dict()[name])
    result = predict_qnep(file, xyz, tmp_path, device="cpu")
    assert np.isfinite(result["rmse_f"])
    assert not (tmp_path / "charge_train.out").exists()
    file.write_text(file.read_text().replace("format_version 1", "format_version 2"))
    with pytest.raises(ValueError, match="format_version"):
        load_qnep_txt(file)


def test_plain_training(inputs, tmp_path):
    config, data = inputs
    config.write_text(INPUT.replace("stage2 0", "stage2 1") + "lambda_v 0\n")
    out = tmp_path / "out"
    metrics = train_qnep(config, data, output_dir=out, valid_ratio=0.25, run_seed=123,
                         device="cpu")
    assert metrics["model"] == "nep" and metrics["accelerator"] == "eager"
    assert metrics["stage2"] and metrics["epochs_run"] == 2
    assert np.isfinite(metrics["valid_loss"])
    assert np.loadtxt(out / "energy_train.out").shape == (6, 2)
    assert np.loadtxt(out / "energy_test.out").shape == (2, 2)
    assert not list(out.glob("charge_*.out"))
    for name in ("nep_final.txt", "nep_best.txt"):
        assert load_qnep_txt(out / name).model_name == "nep"
    assert (out / "checkpoint.pt").is_file()
    if os.getenv("GPUMD_ROOT") and (Path(os.environ["GPUMD_ROOT"]) / "src/gpumd").is_file():
        gpumd = Path(os.environ["GPUMD_ROOT"]).resolve() / "src/gpumd"
        (out / "model.xyz").write_text("\n".join(data.read_text().splitlines()[:6]).replace(" charge=1", "") + "\n")
        (out / "run.in").write_text("potential nep_final.txt\nvelocity 1\nensemble nve\n"
                                    "time_step 0\ndump_xyz 1 dump.xyz force precision double\nrun 1\n")
        subprocess.run([gpumd], cwd=out, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES":
                       os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]})
        predict_qnep(out / "nep_final.txt", out / "model.xyz", out / "pred", device="cpu")
        pred = np.loadtxt(out / "pred/force_train.out")[:, :3]
        md = np.loadtxt(out / "dump.xyz", skiprows=2, usecols=(4, 5, 6))
        np.testing.assert_allclose(pred, md, atol=2e-5)


def test_plain_resume_and_finetune(inputs, tmp_path):
    config, data = inputs
    out = tmp_path / "out"
    kw = dict(device="cpu", run_seed=7, valid_ratio=0)
    config.write_text(INPUT.replace("epoch 2", "epoch 1"))
    first = train_qnep(config, data, output_dir=out, **kw)
    assert first["best_epoch"] == 1
    assert (out / "nep_best.txt").exists()
    fresh = train_qnep(config, data, output_dir=tmp_path / "fine",
                       finetune_from=out / "nep_final.txt", **kw)
    assert np.isfinite(fresh["loss"])
    config.write_text(INPUT)
    resumed = train_qnep(config, data, output_dir=out, restart=True, **kw)
    assert resumed["epochs_run"] == 2
    assert torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)["epoch"] == 2


@pytest.mark.parametrize("line", ["l_max 4 3 0", "basis_size 17 6", "cutoff 5 2", "n_max 6 15",
                                 "l_max 8 2 1 1 1 1 1\nn_max 6 14"])
def test_master_rejects_unsupported_layout(inputs, line):
    path, _ = inputs
    path.write_text(INPUT + line + "\n")
    with pytest.raises(ValueError, match="GPUMD|angular cutoff"):
        parse_qnep_in(path)


@pytest.mark.parametrize("line, radius, factor", [
    ("", 2.5, 0.7),
    ("zbl 2.1", 2.1, 0.7),
    ("use_typewise_cutoff zbl 0.8 # alias", 2.5, 0.8),
    ("zbl 2\nuse_typewise_cutoff_zbl 0.9", 2, 0.9),
    ("use_typewise_cutoff_zbl off", 2.5, None),
    ("zbl off", None, None),
])
def test_zbl_roundtrip(inputs, tmp_path, line, radius, factor):
    path, _ = inputs
    path.write_text(INPUT + line + "\n")
    model = QNEPModel(parse_qnep_in(path))
    target = tmp_path / "nep.txt"
    model.save_qnep_txt(target, 64, 32)
    restored = load_qnep_txt(target)
    assert model.zbl == restored.zbl == radius
    assert getattr(restored, "zbl_typewise_factor", None) == factor
    if radius is not None:
        torch.testing.assert_close(restored.zbl_rc_outer_pair, model.zbl_rc_outer_pair)


def test_zbl_file_and_invalid_factor(inputs, tmp_path):
    path, _ = inputs
    (tmp_path / "zbl.in").write_text("1 2 1 1 1 1 1 1 1 1\n" * 3)
    path.write_text(INPUT + "zbl zbl.in\n")
    cfg = parse_qnep_in(path)
    assert len(cfg["zbl_flexible"]) == 3 and cfg["zbl"] == 2
    assert "typewise_cutoff_zbl_factor" not in cfg
    target = tmp_path / "flexible.txt"
    QNEPModel(cfg).save_qnep_txt(target, 64, 32)
    assert load_qnep_txt(target).config["zbl_flexible"] == cfg["zbl_flexible"]
    for line in ("use_typewise_cutoff zbl 0.1", "use_typewise_cutoff zbl nan",
                 "use_typewise_cutoff 0.7", "use_typewise_cutoff_zbl"):
        path.write_text(INPUT + line + "\n")
        with pytest.raises(ValueError):
            parse_qnep_in(path)


def test_resume_legacy_without_zbl(inputs, tmp_path):
    path, data = inputs
    path.write_text(INPUT.replace("epoch 2", "epoch 1") + "zbl off\n")
    out = tmp_path / "initial"
    kw = dict(device="cpu", run_seed=7, valid_ratio=0)
    train_qnep(path, data, output_dir=out, **kw)
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    ck.pop("zbl_settings")
    torch.save(ck, out / "checkpoint.pt")
    path.write_text(INPUT)
    train_qnep(path, data, output_dir=out, restart=True, **kw)
    assert load_qnep_txt(out / "nep_final.txt").zbl is None
    train_qnep(path, data, output_dir=tmp_path / "fine", finetune_from=out / "nep_final.txt", **kw)
    assert load_qnep_txt(tmp_path / "fine/nep_final.txt").zbl is None


@pytest.mark.parametrize("name, mode", [("nep", 0), ("qnep3", 3)])
def test_example_zbl_defaults(name, mode):
    root = Path(__file__).resolve().parents[1]
    path = root / "examples" / name / "nep.in"
    cfg = parse_qnep_in(path)
    assert cfg["charge_mode"] == mode
    assert {"zbl", "typewise_cutoff_zbl_factor"} <= cfg["_explicit"]
    assert cfg["zbl"] == 2.5 and cfg["typewise_cutoff_zbl_factor"] == 0.7
    if name == "nep":
        assert path.read_text().strip() in (root / "README.md").read_text()
