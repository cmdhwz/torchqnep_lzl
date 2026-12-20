"""Ordinary NEP training, charge labels and optional GPUMD integration."""

import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from torchnep_qnep import QNEPModel, load_qnep_txt, parse_qnep_in, predict_qnep, train_qnep
from torchnep_qnep.data import read_qnep_xyz, training_structures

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
