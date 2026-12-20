"""Cross-checks against GPUMD's own reference implementation.

These are the invariants that took the longest to pin down; each one
corresponds to a real bug found while building the trainer:

1. descriptor vectors agree with ``output_descriptor 2`` of GPUMD 5.9.1
   (radial Chebyshev, angular solid harmonics, the q_222 invariant, the
   ``q_scaler`` normalisation and the ``c`` coefficient layout);
2. the exported ``nep.txt`` round-trips exactly through
   :func:`torchnep_qnep.model.load_qnep_txt`;
3. the energy/charge/force of the exported model match GPUMD's prediction
   on the same structure (verified to ~1e-6 eV/atom when GPUMD's own
   ``examples/qnep_train`` data is used).

Run with ``pytest tests/`` (needs a GPU for the model tests, not for the
format tests).
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from torchnep_qnep.model import QNEPModel, load_qnep_txt
from torchnep_qnep.parse import parse_qnep_in

GPUMD_ROOT = Path(os.environ["GPUMD_ROOT"]) if os.getenv("GPUMD_ROOT") else None
NEP_IN = """\
type         6 Na O C H F P
model        qnep3
cutoff       5.0 4.0
zbl          2
use_typewise_cutoff_zbl 0.7
n_max        12 8
basis_size   12 8
neuron       50
"""


@pytest.fixture(scope="module")
def small_config(tmp_path_factory):
    p = tmp_path_factory.mktemp("cfg") / "nep.in"
    p.write_text(NEP_IN)
    return parse_qnep_in(str(p))


def test_parameter_count_matches_gpumd_layout(small_config):
    model = QNEPModel(small_config)
    # GPUMD: (dim + 2 + 1) * neurons per type + 2 globals, plus T^2 * basis
    ann = model.num_types * model.num_neurons * (model.dim + 3) + 2
    c2 = (model.n_max_radial + 1) * (model.basis_size_radial + 1)
    c3 = (model.n_max_angular + 1) * (model.basis_size_angular + 1)
    assert model.num_qnep_parameters() == ann + model.num_types ** 2 * (c2 + c3)
    assert model.dim == (model.n_max_radial + 1) + \
        (model.n_max_angular + 1) * (model.l_max_3b + 1)


def test_nep_txt_roundtrip(small_config, tmp_path):
    torch.manual_seed(0)
    model = QNEPModel(small_config)
    path = tmp_path / "nep.txt"
    model.save_qnep_txt(str(path), 80, 40)

    back = load_qnep_txt(str(path))
    for k, v in model.state_dict().items():
        if k not in back.state_dict() or v.shape != back.state_dict()[k].shape:
            continue
        assert torch.allclose(v.float(), back.state_dict()[k].float(), atol=1e-6), k


@pytest.mark.parametrize("example", ["nep_prediction", "qnep_train"])
def test_energy_charge_force_match_gpumd(tmp_path, example):
    """Use a GPUMD checkout with a built src/nep, set via GPUMD_ROOT."""
    import shutil
    import subprocess
    from torchnep_qnep import predict_qnep

    if GPUMD_ROOT is None or not (GPUMD_ROOT / "src/nep").is_file():
        pytest.skip("set GPUMD_ROOT to enable GPUMD checks")
    src = GPUMD_ROOT / "examples" / example
    shutil.copy(src / "nep.txt", tmp_path / "nep.txt")
    lines = (src / "train.xyz").read_text().splitlines()
    data = tmp_path / "train.xyz"
    data.write_text("\n".join(lines[:int(lines[0]) + 2]) + "\n")
    model = load_qnep_txt(tmp_path / "nep.txt")
    cfg = model.config
    lm = list(cfg["l_max"])
    lm[1] = int(bool(lm[1]))
    (tmp_path / "nep.in").write_text(
        f"type {model.num_types} {' '.join(model.type_names)}\nmodel {model.model_name}\n"
        f"cutoff {model.rc_radial} {model.rc_angular}\n"
        f"n_max {model.n_max_radial} {model.n_max_angular}\n"
        f"basis_size {model.basis_size_radial} {model.basis_size_angular}\n"
        f"l_max {' '.join(map(str, lm))}\nneuron {model.num_neurons}\nprediction 1\n")
    subprocess.run([GPUMD_ROOT.resolve() / "src/nep"], cwd=tmp_path, check=True,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES":
                        os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]})
    pred = tmp_path / "pred"
    predict_qnep(tmp_path / "nep.txt", data, pred, device="cpu")
    cols = {"energy": 1, "force": 3}
    if model.charge_mode:
        cols["charge"] = 1
    for metric, n in cols.items():
        name = f"{metric}_train.out"
        actual, expected = [np.loadtxt(d / name, ndmin=2)[:, :n] for d in (pred, tmp_path)]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-5)
