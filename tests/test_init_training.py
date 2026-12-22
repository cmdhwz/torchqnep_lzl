import pytest
from torchnep_qnep.parse import parse_qnep_in

@pytest.mark.parametrize('flag', ['descriptor_standardize', 'radial_orthogonal'])
@pytest.mark.parametrize('value', ['2', '-1', 'true', '1 0'])
def test_invalid_initialization_flags(tmp_path, flag, value):
    p = tmp_path / 'nep.in'
    p.write_text(f'type 1 H\n{flag} {value}\n')
    with pytest.raises(ValueError):
        parse_qnep_in(str(p))

import shutil
import torch
from torchnep_qnep import load_qnep_txt, train_qnep
from test_nep import INPUT


def _inputs(tmp_path):
    cfg = tmp_path / "nep.in"
    cfg.write_text(INPUT.replace("epoch 2", "epoch 1") + "energy_reference 0\n")
    xyz = tmp_path / "train.xyz"
    xyz.write_text("".join(
        '4\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3:forces:R:3 '
        f'energy={-8 + i / 100} pbc="T T T"\n'
        f'Si 4 4 4 0 0 0\nO {5.4 + i / 50} 4 4 1 0 0\n'
        'O 4 5.4 4 -1 0 0\nSi 5 5 5 0 0 0\n' for i in range(4)))
    return cfg, xyz


def _train(cfg, xyz, out, **kwargs):
    return train_qnep(cfg, xyz, output_dir=out, valid_ratio=0, run_seed=123,
                      device="cpu", accelerator="eager", **kwargs)


def _compare(a, b):
    a, b = (load_qnep_txt(p) for p in (a, b))
    for name, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=1e-6)


def test_fresh_export_restart_and_finetune(tmp_path):
    cfg, xyz = _inputs(tmp_path)
    initial = tmp_path / "initial"
    _train(cfg, xyz, initial, radial_orthogonal=1, descriptor_standardize=1)
    exported = load_qnep_txt(initial / "nep_final.txt")
    ck = torch.load(initial / "checkpoint.pt", map_location="cpu", weights_only=False)
    for name, value in exported.state_dict().items():
        torch.testing.assert_close(value, ck["model"][name], rtol=1e-5, atol=1e-6, check_dtype=False)
    assert torch.isfinite(exported.q_scaler).all()

    # Older checkpoints can contain the scaler only in their model state.
    ck.pop("q_scaler", None)
    torch.save(ck, initial / "checkpoint.pt")
    a, b = tmp_path / "restart_a", tmp_path / "restart_b"
    shutil.copytree(initial, a)
    shutil.copytree(initial, b)
    cfg.write_text(cfg.read_text().replace("epoch 1", "epoch 2"))
    _train(cfg, xyz, a, restart=True)
    _train(cfg, xyz, b, restart=True, radial_orthogonal=1, descriptor_standardize=1)
    _compare(a / "nep_final.txt", b / "nep_final.txt")

    cfg.write_text(cfg.read_text().replace("epoch 2", "epoch 1"))
    source = initial / "nep_final.txt"
    a, b = tmp_path / "fine_a", tmp_path / "fine_b"
    _train(cfg, xyz, a, finetune_from=source)
    _train(cfg, xyz, b, finetune_from=source, radial_orthogonal=1, descriptor_standardize=1)
    _compare(a / "nep_final.txt", b / "nep_final.txt")


@pytest.mark.parametrize("flag", ["radial_orthogonal", "descriptor_standardize"])
def test_gpumd_conflict(tmp_path, flag):
    cfg, xyz = _inputs(tmp_path)
    with pytest.raises(ValueError, match="conflict"):
        _train(cfg, xyz, tmp_path / "out", use_gpumd_qscaler=1, **{flag: 1})


@pytest.mark.parametrize("value", [2, -1, "1", 0.5])
def test_invalid_override(tmp_path, value):
    cfg, xyz = _inputs(tmp_path)
    with pytest.raises(ValueError, match="radial_orthogonal"):
        _train(cfg, xyz, tmp_path / "out", radial_orthogonal=value)

@pytest.mark.parametrize("value", [0, -1, True, "0.1", float("nan"), float("inf"), None])
def test_invalid_metric_ridge(tmp_path, value):
    import json
    from torchnep_qnep.accuracy import load_config
    config = tmp_path / "accuracy.json"
    config.write_text(json.dumps({"radial_metric_ridge": value}))
    with pytest.raises(ValueError, match="radial_metric_ridge"):
        load_config(config)


def test_metric_ridge_fresh_and_restart(tmp_path):
    import json
    cfg, xyz = _inputs(tmp_path)
    options = tmp_path / "accuracy.json"
    options.write_text(json.dumps({"radial_metric_ridge": 0.01}))
    initial = tmp_path / "initial_metric"
    _train(cfg, xyz, initial, accuracy_config=options)
    exported = load_qnep_txt(initial / "nep_final.txt")
    assert torch.isfinite(exported.c_param_2).all()
    a, b = tmp_path / "restart_a", tmp_path / "restart_b"
    shutil.copytree(initial, a)
    shutil.copytree(initial, b)
    cfg.write_text(cfg.read_text().replace("epoch 1", "epoch 2"))
    _train(cfg, xyz, a, restart=True)
    _train(cfg, xyz, b, restart=True, accuracy_config=options)
    _compare(a / "nep_final.txt", b / "nep_final.txt")


def test_metric_ridge_gpumd_conflict(tmp_path):
    cfg, xyz = _inputs(tmp_path)
    options = tmp_path / "accuracy.json"
    options.write_text('{"radial_metric_ridge": 0.01}')
    with pytest.raises(ValueError, match="conflict"):
        _train(cfg, xyz, tmp_path / "out", use_gpumd_qscaler=1, accuracy_config=options)
