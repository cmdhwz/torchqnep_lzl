import json

import pytest
import torch

from torchnep_qnep.train import train_qnep


def test_joint_physics_training_and_blocked_calibration(tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return path

    config = tmp_path / "nep.in"
    config.write_text(
        "type 3 Ba Ti S\nmodel qnep3\ncutoff 4 3.5\nzbl off\n"
        "n_max 1 1\nbasis_size 2 2\nl_max 2 2 0\nneuron 4\n"
        "batch 8\nepoch 1\nstage2 0\nlambda_q 0.1\n"
    )
    xyz = tmp_path / "train.xyz"
    with xyz.open("w") as stream:
        for i in range(8):
            stream.write(
                '4\nLattice="8 0 0 0 8 0 0 0 8" '
                'Properties=species:S:1:pos:R:3:forces:R:3 '
                f'energy={-1 + i * .01} pbc="T T T" charge=0\n'
                f"Ba 1 1 1 {i*.001} 0 0\n"
                f"Ti {2+i*.01} 1 1 0 {i*.002} 0\n"
                f"S 1 2 1 0 0 {i*.003}\n"
                f"S 1 1 {2+i*.01} 0 0 {-i*.001}\n"
            )
    template = [[0.1, 0, 0], [0, 0, 0.1], [0, 0.1, 0], [0, 0, -0.1]]
    pair = dict(group_id="p", split="train", pressure_GPa=0, path_id="p",
                **{"lambda": 1}, natoms=4, n_ti=1, fixed_60_frame_id=0,
                fixed_150_frame_id=1, state_60_frame_id=2, state_150_frame_id=3,
                energy_label_available=True, projection_label_available=True,
                displacement_template_60=template, displacement_template_150=template)
    write("pairs.json", {"groups": [pair]})
    axis = [0, 0, 1]
    groups = {
        "d3": [dict(id="d", pressure_GPa=0, plus=1, minus=0, n=1)],
        "axial": [dict(id="a", pressure_GPa=0, center=0, state=1, n=1, atoms=[1], axis=axis)],
        "collective": [dict(id="c", pressure_GPa=0, center=0, chain=1, all=2,
                            chain_atoms=[1], all_atoms=[1, 2], axis=axis)],
        "fc": [dict(id="f", pressure_GPa=0, first=0, second=1, dq=.05, axis=axis,
                    shells=[dict(name="self", atoms=[1], weight=1)])],
        "ring_E": [dict(id="re", pressure_GPa=0, state=1, ref=0, n=1)],
        "ring_F": [dict(id="rf", pressure_GPa=0, state=1, atoms=[1], directions=[[0, 1, 0]])],
        "gz": [dict(id="gz", pressure_GPa=0, com60=1, free60=0, com150=3, free150=2, n=1)],
        "thermal": [dict(id="t", pressure_GPa=0, state=1, atoms=[1, 2], axis=axis,
                         radial=[[1, 0, 0], [0, 0, 0]], mask=[True, False])],
    }
    ids = [f"frame_{i}" for i in range(8)]
    write("directed_manifest.json", dict(
        groups=groups, frame_ids=dict(train=ids, valid=[]),
        frames={str(i): {"case_id": name} for i, name in enumerate(ids)}))
    terms = ("d3", "axial", "collective", "fc", "angular", "thermal")
    calibration = {"status": "ready", "lambdas": {term: .01 for term in terms}}
    cal_path = write("calibration.json", calibration)
    scales = {key: 1. for key in (
        "sigma_D", "sigma_axial_E", "sigma_axial_F", "sigma_collective_E",
        "sigma_collective_F", "sigma_angular_E", "sigma_angular_F", "sigma_Gz",
        "sigma_T", "FC_shell_floor", "FC_atom_floor")}
    write("directed.json", dict(seed=1, scales=scales, manifest="directed_manifest.json",
                                calibration="calibration.json",
                                base_coefficients=dict(ang=.01, coop=.01, proj=.01)))
    pes = write("pes.json", dict(
        enabled=True, train_only=True, projection_mode="species_mean", manifest="pairs.json",
        directed_config="directed.json", sigma_ang=1, sigma_coop=1, sigma_proj=1,
        alpha_ang=1, alpha_coop=1, alpha_proj=1, low_pressure_sigma_multiplier=1,
        calibration_floor=1, ramp_steps=0, pressure_weights={"0": 1}))
    kwargs = dict(config_file=str(config), data_file=str(xyz), pes_config=str(pes),
                  device="cpu", dtype="float64", run_seed=1, valid_ratio=0)
    output = tmp_path / "output"
    train_qnep(output_dir=str(output), **kwargs)
    metrics = json.loads((output / "history.json").read_text())[-1]["physics"]
    for term in ("ang", "coop", "proj"):
        assert "pes_" + term in metrics
    for term in terms:
        assert "directed_" + term in metrics
    weighted = [value for key, value in metrics.items()
                if key.startswith(("pes_weighted_", "directed_weighted_"))]
    assert len(weighted) == 9
    assert metrics["total"] == pytest.approx(metrics["native"] + sum(weighted))
    checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert checkpoint["pes_state"]["step"] == 1

    # A diagnostic draw must not advance the actual nine-term training schedule.
    options = write("probe.json", {"gradient_batches": 1})
    probed = tmp_path / "probed"
    train_qnep(output_dir=str(probed), accuracy_config=options, **kwargs)
    after = torch.load(probed / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert after["pes_state"] == checkpoint["pes_state"]
    for k, v in checkpoint["model"].items():
        torch.testing.assert_close(after["model"][k], v, rtol=0, atol=0)
    report = json.loads((probed / "gradient_probe.json").read_text())
    assert all("directed_" + term in report["terms"] for term in terms)

    calibration["status"] = "blocked_missing_gz"
    cal_path.write_text(json.dumps(calibration))
    with pytest.raises(ValueError, match="calibration is not ready"):
        train_qnep(output_dir=str(tmp_path / "blocked"), **kwargs)
