import numpy as np
import pytest
import torch

from torchnep_qnep import load_qnep_txt, train_qnep
from test_nep import INPUT


@pytest.mark.parametrize("mode", ["nep", "qnep2"])
def test_large_reference_training_and_restart(tmp_path, mode):
    paths = []
    for shifted in (False, True):
        root = tmp_path / str(shifted)
        root.mkdir()
        cfg = root / "nep.in"
        cfg.write_text(INPUT.replace("model nep", "model " + mode).replace("epoch 2", "epoch 1")
                       + ("energy_reference 10000 20000\n" if shifted else "energy_reference 0\n"))
        xyz = root / "train.xyz"
        xyz.write_text("".join(
            '4\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3:forces:R:3 '
            f'energy={-8 + i / 8192 + (60000 if shifted else 0)} pbc="T T T" charge=0\n'
            f'Si 4 4 4 0 0 0\nO {5.4 + i / 50} 4 4 1 0 0\n'
            'O 4 5.4 4 -1 0 0\nSi 5 5 5 0 0 0\n' for i in range(8)))
        out = root / "out"
        metrics = train_qnep(cfg, xyz, output_dir=out, valid_ratio=0.25,
                             run_seed=123, device="cpu")
        paths.append((cfg, xyz, out, metrics))

    for key in ("loss", "valid_loss"):
        assert paths[0][3][key] == pytest.approx(paths[1][3][key], abs=1e-6)
    for split in ("train", "test"):
        a, b = (np.loadtxt(p[2] / f"energy_{split}.out") for p in paths)
        np.testing.assert_allclose(b - a, 15000, atol=1e-6, rtol=0)
    a, b = (load_qnep_txt(p[2] / "nep_final.txt") for p in paths)
    for name, value in a.state_dict().items():
        if name != "energy_reference":
            torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=1e-6)
    torch.testing.assert_close(b.energy_reference, torch.tensor([10000., 20000.]))

    # Restart must center using the checkpoint reference, not the new input value.
    for cfg, xyz, out, _ in paths:
        cfg.write_text(cfg.read_text().replace("epoch 1", "epoch 2")
                       .replace("energy_reference 10000 20000", "energy_reference 30000 40000"))
        train_qnep(cfg, xyz, output_dir=out, valid_ratio=0.25,
                   run_seed=123, device="cpu", restart=True)
    a, b = (load_qnep_txt(p[2] / "nep_final.txt") for p in paths)
    torch.testing.assert_close(b.energy_reference, torch.tensor([10000., 20000.]))
    for name, value in a.state_dict().items():
        if name != "energy_reference":
            torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=1e-6)
    for split in ("train", "test"):
        a, b = (np.loadtxt(p[2] / f"energy_{split}.out") for p in paths)
        np.testing.assert_allclose(b - a, 15000, atol=1e-6, rtol=0)


def test_parity_missing_energy_keeps_zero(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from torchnep_qnep import predict
    result = dict(E_pred=np.array([1, 2], dtype=np.float32),
                  E_ref=np.array([3, 0], dtype=np.float32),
                  F_pred=None, V_pred=None, q=np.array([]))
    monkeypatch.setattr(predict, "_forward_all", lambda *args: result)
    store = SimpleNamespace(energy_offsets=np.array([100., 200.]), natoms=[2, 2],
                            has_energy_flag=[True, False], has_forces_flag=[False, False],
                            has_virial_flag=[False, False])
    predict.write_parity_files(SimpleNamespace(charge_mode=0), store, tmp_path, "train", {})
    np.testing.assert_array_equal(np.loadtxt(tmp_path / "energy_train.out"), [[51, 53], [102, 0]])


@pytest.mark.parametrize("setting", ["input", "override", "default"])
def test_charge_init_with_gpumd_scaler(tmp_path, setting):
    cfg = tmp_path / "nep.in"
    cfg.write_text(INPUT.replace("model nep", "model qnep2").replace("epoch 2", "epoch 1")
                   + "use_gpumd_qscaler 1\nenergy_reference 0\n"
                   + ("charge_init 0\n" if setting == "input" else ""))
    xyz = tmp_path / "train.xyz"
    xyz.write_text('4\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3:forces:R:3 '
                   'energy=-8 pbc="T T T" charge=0\n'
                   'Si 4 4 4 0 0 0\nO 5.4 4 4 0 0 0\nO 4 5.4 4 0 0 0\nSi 5 5 5 0 0 0\n')
    out = tmp_path / "out"
    kwargs = {"charge_init": 0.0} if setting == "override" else {}
    train_qnep(cfg, xyz, output_dir=out, valid_ratio=0, run_seed=123, device="cpu", **kwargs)
    model = load_qnep_txt(out / "nep_final.txt")
    assert all((torch.count_nonzero(net.w1[1]) == 0) == (setting != "default")
               for net in model.fitting_nets)


@pytest.mark.parametrize("value", ["-1", "nan", "inf"])
def test_invalid_charge_init(tmp_path, value):
    from torchnep_qnep import parse_qnep_in
    cfg = tmp_path / "nep.in"
    cfg.write_text(INPUT.replace("model nep", "model qnep2") + f"charge_init {value}\n")
    with pytest.raises(ValueError, match="charge_init"):
        parse_qnep_in(cfg)
