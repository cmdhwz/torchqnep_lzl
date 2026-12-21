import json

import pytest
import torch

from torchnep_qnep import train_qnep


@pytest.fixture
def case(tmp_path):
    config = tmp_path / "nep.in"
    base = ("type 4 Na Cl O H\nmodel nep\ncutoff 3 3\nn_max 1 1\n"
            "basis_size 2 2\nl_max 4 0 0\nneuron 4\nbatch 2\n"
            "lambda_e 1\nlambda_f 1\nlambda_v 0\nstage2 0\nweight_decay 0\n")
    config.write_text(base + "epoch 1\n")
    xyz = tmp_path / "train.xyz"
    frame = ('3\nLattice="10 0 0 0 10 0 0 0 10" '
             'Properties=species:S:1:pos:R:3:forces:R:3 energy=0 pbc="T T T"\n'
             'Na 0 0 0 0.1 0 0\nO 1 0 0 -0.1 0 0\nH 2 0 0 0 0 0\n')
    xyz.write_text(frame * 4)
    settings = {"enabled": True, "weights": {"ion": .05, "shell": .1, "sr": 0, "lr": 0},
                "shells": {k: [1.5, 2.5] for k in ("Na-O", "Na-H", "Cl-O", "Cl-H")}}
    ion = tmp_path / "ion.json"
    ion.write_text(json.dumps(settings))
    return config, base, xyz, ion, settings


@pytest.mark.parametrize("disabled", [None, False])
def test_ion_disabled(case, tmp_path, disabled):
    config, _, xyz, ion, _ = case
    if disabled is False:
        ion.write_text(json.dumps({"enabled": False}))
    train_qnep(str(config), str(xyz), output_dir=str(tmp_path / "out"), device="cpu",
               run_seed=8, ion_config=str(ion) if disabled is False else None)
    checkpoint = torch.load(tmp_path / "out" / "checkpoint.pt", weights_only=False, map_location="cpu")
    assert checkpoint.get("ion_config") is None
    assert "ion" not in json.loads((tmp_path / "out" / "history.json").read_text())[0]


def test_ion_training_resume_and_config_guard(case, tmp_path):
    config, base, xyz, ion, settings = case
    out = tmp_path / "out"
    common = dict(device="cpu", run_seed=8, ion_config=str(ion), checkpoint_interval=1)
    train_qnep(str(config), str(xyz), output_dir=str(out), **common)
    first = torch.load(out / "checkpoint.pt", weights_only=False, map_location="cpu")
    assert first["ion_config"] == settings
    assert first["ion_step"] == 2
    assert "ion" in json.loads((out / "history.json").read_text())[0]
    config.write_text(base + "epoch 2\n")
    train_qnep(str(config), str(xyz), output_dir=str(out), restart=True, **common)
    second = torch.load(out / "checkpoint.pt", weights_only=False, map_location="cpu")
    assert second["ion_step"] == 4
    settings["weights"]["ion"] = .2
    ion.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="ion configuration"):
        train_qnep(str(config), str(xyz), output_dir=str(out), restart=True, **common)
    with pytest.raises(ValueError, match="ion configuration"):
        train_qnep(str(config), str(xyz), output_dir=str(out), restart=True, device="cpu")


def test_ion_enabled_requires_boolean(case, tmp_path):
    config, _, xyz, ion, _ = case
    ion.write_text(json.dumps({"enabled": "true"}))
    with pytest.raises(ValueError, match="boolean"):
        train_qnep(str(config), str(xyz), output_dir=str(tmp_path / "out"), ion_config=str(ion))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ion_cuda_graph_resume_stage2_tail(case, tmp_path):
    config, base, xyz, ion, _ = case
    xyz.write_text("\n".join(xyz.read_text().splitlines()[:15]) + "\n")
    base = base.replace("stage2 0", "stage2 1\nstart_stage2 1")
    config.write_text(base + "epoch 1\n")
    out = tmp_path / "out"
    common = dict(device="cuda:0", run_seed=8, ion_config=str(ion), checkpoint_interval=1)
    first = train_qnep(str(config), str(xyz), output_dir=str(out), **common)
    assert first["accelerator"] == "cuda-ion-graph"
    config.write_text(base + "epoch 2\n")
    second = train_qnep(str(config), str(xyz), output_dir=str(out), restart=True, **common)
    assert second["accelerator"] == "cuda-ion-graph"
    checkpoint = torch.load(out / "checkpoint.pt", weights_only=False, map_location="cpu")
    assert checkpoint["ion_step"] == 4
