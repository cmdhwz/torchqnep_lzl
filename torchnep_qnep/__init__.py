"""TorchNEP-based qNEP trainer — fast replacement for GPUMD's SNES trainer.

Trains the GPUMD ``model qnep3`` potential (charge-aware NEP with reciprocal-
space Ewald + self-energy correction) with AdamW + analytical forces, and
exports a ``nep.txt`` that GPUMD loads unchanged.

Public API
----------
``train_qnep(config_file, data_file, ...)``  — full training run.
``predict_qnep(model_txt, data_file, ...)``  — GPUMD-style parity outputs.
``load_qnep_txt(path)``                      — read a qnep2/qnep3 model file.

Command line
------------
``python -m torchnep_qnep --data train.xyz --config nep.in --time-budget 3600``
"""

__version__ = "0.1.0"

from .data import QNEPDataStore, read_qnep_xyz
from .model import QNEPModel, load_qnep_txt
from .parse import parse_qnep_in
from .predict import predict_qnep, write_parity_files
from .train import train_qnep

__all__ = [
    "QNEPModel", "QNEPDataStore", "load_qnep_txt", "read_qnep_xyz",
    "parse_qnep_in", "predict_qnep", "write_parity_files", "train_qnep",
]
