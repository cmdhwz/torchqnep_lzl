"""Command-line entry point: ``python -m torchnep_qnep`` (or ``qnep-train``).

Examples
--------
Train for at most one hour on the supplied dataset::

    python -m torchnep_qnep --data train.xyz --config nep.in \
        --output output --time-budget 3600

Predict with the resulting model and write GPUMD-style parity files::

    python -m torchnep_qnep --predict output/nep_best.txt --data train.xyz
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="GPUMD NEP4, qNEP2 and qNEP3 training with TorchNEP",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config", default="nep.in", help="nep.in file")
    p.add_argument("--data", default="train.xyz", help="training extxyz")
    p.add_argument("--valid", default=None,
                   help="separate validation extxyz (overrides --valid-ratio)")
    p.add_argument("--valid-ratio", type=float, default=None,
                   help="fraction of --data held out for validation")
    p.add_argument("--output", default="output", help="output directory")
    p.add_argument("--device", default=None,
                   help="cuda / cuda:0 / cpu, or a comma-separated GPU list "
                        "such as 0,1 to train data-parallel on several GPUs")
    p.add_argument("--seed", type=int, default=None, help="random seed")
    p.add_argument("--restart", action="store_true",
                   help="resume from <output>/checkpoint.pt")
    p.add_argument("--finetune-from", default=None,
                   help="initialise from a GPUMD nep.txt")
    p.add_argument("--time-budget", type=float, default=None,
                   help="wall-clock budget in seconds (e.g. 3600 = 1 hour)")
    p.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    p.add_argument("--accelerator", choices=("auto", "eager", "cuda"), default="auto",
                   help="auto tries cached FP32 training on a single NVIDIA GPU "
                        "with compact neighbors and cuda-bindings (fast extra). "
                        "Use eager for streaming PyTorch; cuda uses fused predictions for physics loss, or requires caching otherwise.")
    p.add_argument("--neighbor-mode", default="compact",
                   choices=("compact", "on_the_fly"))
    p.add_argument("--checkpoint-interval", type=int, default=25)
    p.add_argument("--export-legacy", dest="export_legacy",
                   action="store_true", default=None,
                   help="also write nep4_charge2 copies (*_legacy.txt) for "
                        "gpumd-wpe; on by default for qnep2 with energy_reference 0")
    p.add_argument("--no-export-legacy", dest="export_legacy",
                   action="store_false", help="do not write legacy copies")
    p.add_argument("--accuracy-config", help="optional single-device training experiments JSON")
    p.add_argument("--ion-config", default=None, help="optional ion loss JSON")
    p.add_argument("--pes-config", default=None, help="optional physical loss JSON")
    p.add_argument("--predict", default=None, metavar="NEP_TXT",
                   help="skip training: predict with this model file")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    from .predict import predict_qnep
    if args.predict:
        rmse = predict_qnep(args.predict, args.data, output_dir=args.output,
                            dtype=args.dtype, device=args.device)
        print(json.dumps(rmse, indent=2))
        return 0

    if args.accuracy_config and ((args.device and "," in args.device) or "LOCAL_RANK" in os.environ or os.environ.get("WORLD_SIZE", "1") != "1"):
        raise ValueError("accuracy experiments require a single process")

    if args.pes_config and ((args.device and "," in args.device) or "LOCAL_RANK" in os.environ or os.environ.get("WORLD_SIZE", "1") != "1"):
        raise ValueError("PES training requires a single process")

    if args.ion_config and ((args.device and "," in args.device) or "LOCAL_RANK" in os.environ or os.environ.get("WORLD_SIZE", "1") != "1"):
        from .train import _ion_options
        if _ion_options(args.ion_config) is not None:
            raise ValueError("ion training requires a single process")

    # Multi-GPU: "--device 0,1" re-launches this command under torchrun.
    # Under torchrun itself, LOCAL_RANK is set and we run one rank here.
    from .ddp import launch_ddp, train_qnep_ddp
    if args.device and "," in args.device and "LOCAL_RANK" not in os.environ:
        return launch_ddp(args.device, argv)

    if "LOCAL_RANK" in os.environ or os.environ.get("WORLD_SIZE", "1") != "1":
        if args.accelerator == "cuda":
            raise ValueError("the cached CUDA accelerator requires a single GPU")
        metrics = train_qnep_ddp(
            config_file=args.config, data_file=args.data,
            valid_file=args.valid, valid_ratio=args.valid_ratio,
            output_dir=args.output, run_seed=args.seed,
            restart=args.restart, finetune_from=args.finetune_from,
            dtype=args.dtype, neighbor_mode=args.neighbor_mode,
            checkpoint_interval=args.checkpoint_interval,
            time_budget=args.time_budget, export_legacy=args.export_legacy)
        return 0 if (metrics is not None or int(os.environ.get("RANK", 0)) > 0) else 1

    from .train import train_qnep
    metrics = train_qnep(
        config_file=args.config, data_file=args.data,
        valid_file=args.valid, valid_ratio=args.valid_ratio,
        output_dir=args.output, device=args.device, run_seed=args.seed,
        accelerator=args.accelerator,
        restart=args.restart, finetune_from=args.finetune_from,
        dtype=args.dtype, neighbor_mode=args.neighbor_mode,
        checkpoint_interval=args.checkpoint_interval,
        time_budget=args.time_budget, export_legacy=args.export_legacy, pes_config=args.pes_config, ion_config=args.ion_config,
        accuracy_config=args.accuracy_config)
    return 0 if metrics else 1


if __name__ == "__main__":
    sys.exit(main())
