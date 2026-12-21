import json

import pytest
import torch

from torchnep_qnep import train_qnep
from torchnep_qnep.physics import options


def test_pes_training_resume(tmp_path):
    data = tmp_path / "train.xyz"
    lines = []
    for i in range(4):
        lines += ["2", 'Lattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3:forces:R:3 '
                  f'energy={-1+i*.1} pbc="T T T"',
                  "H 0 0 0 0.1 0 0", f"H {1.1+i*.1} 0 0 -0.1 0 0"]
    data.write_text("\n".join(lines) + "\n")
    group = {"group_id": "g", "split": "train", "pressure_GPa": 10,
             "path_id": "p", "lambda": 1, "natoms": 2, "n_ti": 1,
             "fixed_60_frame_id": 0, "fixed_150_frame_id": 1,
             "state_60_frame_id": 2, "state_150_frame_id": 3,
             "energy_label_available": True, "projection_label_available": False}
    (tmp_path / "pairs.json").write_text(json.dumps({"groups": [group]}))
    pes = tmp_path / "pes.json"
    pes.write_text(json.dumps(dict(enabled=True, train_only=True, manifest="pairs.json",
        sigma_ang=1, sigma_coop=1, sigma_proj=1, alpha_ang=.5, alpha_coop=1,
        alpha_proj=0, low_pressure_sigma_multiplier=2.5, pressure_weights={"10": 1},
        ramp_steps=0, fuse_batches=True)))
    config = tmp_path / "nep.in"
    base = ("type 1 H\ncutoff 3 3\nn_max 2 2\nbasis_size 2 2\n"
            "l_max 4 0 0\nneuron 4\nbatch 2\nlambda_e 1\nlambda_f 1\n"
            "lambda_v 0\nstage2 0\nweight_decay 0\n")
    config.write_text(base + "epoch 1\n")
    out = tmp_path / "out"
    common = dict(device="cpu", run_seed=8, pes_config=str(pes), checkpoint_interval=1)
    train_qnep(str(config), str(data), output_dir=str(out), **common)
    first = torch.load(out / "checkpoint.pt", weights_only=False, map_location="cpu")
    assert first["pes_state"]["step"] == 2
    history = json.loads((out / "history.json").read_text())
    assert "pes_weighted_ang" in history[0]["physics"]
    config.write_text(base + "epoch 2\n")
    train_qnep(str(config), str(data), output_dir=str(out), restart=True, **common)
    second = torch.load(out / "checkpoint.pt", weights_only=False, map_location="cpu")
    assert second["pes_state"]["step"] == 4
    with pytest.raises(ValueError, match="PES enablement"):
        train_qnep(str(config), str(data), output_dir=str(out), restart=True, device="cpu")


def test_pes_option_boundaries(tmp_path):
    path = tmp_path / "pes.json"
    path.write_text(json.dumps(dict(enabled=True, train_only=True, alpha_ang=1)))
    assert options(path, "float32", "auto", 0, None)
    with pytest.raises(ValueError, match="eager"):
        options(path, "float64", "cuda", None, None)
    with pytest.raises(ValueError, match="random"):
        options(path, "float64", "eager", .1, None)
