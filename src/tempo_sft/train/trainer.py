from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from tempo_sft.config import TrainRunConfig, find_repo_root, load_train_config
from tempo_sft.logger import setup_logger


def build_torchrun_command(cfg: TrainRunConfig, train_script: Path) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc_per_node={cfg.nproc_per_node}",
        str(train_script),
        cfg.config_name,
        "--exp-name",
        cfg.exp_name,
        "--checkpoint-base-dir",
        cfg.checkpoint_base_dir,
        "--assets-base-dir",
        cfg.assets_base_dir,
        "--batch-size",
        str(cfg.batch_size),
        "--grad-accum-steps",
        str(cfg.grad_accum_steps),
        "--num-workers",
        str(cfg.num_workers),
    ]
    if cfg.resume:
        cmd.append("--resume")
    return cmd


def build_child_env(cfg: TrainRunConfig, base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(base_env if base_env is not None else os.environ)
    env.update(
        {
            "HF_LEROBOT_HOME": cfg.lerobot_home,
            "LEROBOT_VIDEO_BACKEND": "pyav",
            "TEMPO_DATA_ROOT": cfg.data_root,
            "TEMPO_CKPT_ROOT": cfg.checkpoint_base_dir,
            "SAM2_REPO": cfg.sam2_repo,
            "SAM2_CKPT": cfg.sam2_ckpt,
            "TEMPO_EPOCHS": str(cfg.epochs),
            "TEMPO_ROLLING_SAVE_STEPS": str(cfg.rolling_save_steps),
            "TEMPO_FUSED_ADAMW": "1" if cfg.fused_adamw else "0",
            "TEMPO_SKIP_MASKED_CAMS": "1" if cfg.skip_masked_cams else "0",
            "TEMPO_GRAD_CKPT": "1" if cfg.grad_checkpoint else "0",
            "JAX_PLATFORMS": "cpu",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    return env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch pi05_piper_tempo SFT via torchrun from train.yaml")
    parser.add_argument("--config", type=Path, default=None, help="Path to train.yaml")
    parser.add_argument("--exp-name", default=None, help="Experiment name under checkpoint_base_dir")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Per-GPU micro-batch size")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Gradient accumulation steps")
    parser.add_argument("--num-workers", type=int, default=None, help="PyTorch DataLoader worker count")
    parser.add_argument("--resume", action="store_true", default=None, help="Resume from latest checkpoint")
    parser.add_argument("--print-command", action="store_true", help="Print resolved launch command without executing")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = find_repo_root()
    default_cfg = repo_root / "configs" / "train.yaml"
    cfg_path = args.config if args.config is not None else (default_cfg if default_cfg.is_file() else None)
    cfg = load_train_config(
        cfg_path,
        {
            "exp_name": args.exp_name,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "num_workers": args.num_workers,
            "resume": True if args.resume else None,
            "logging_level": "DEBUG" if args.debug else None,
        },
    )
    log = setup_logger("tempo_sft.train", cfg.logging_level)

    train_script = repo_root / "scripts" / "train_pytorch.py"
    if not train_script.is_file():
        raise FileNotFoundError(f"Training script not found: {train_script}")

    cmd = build_torchrun_command(cfg, train_script)
    env = build_child_env(cfg)

    log.info(
        "Training config=%s exp=%s epochs=%d micro_bs=%d grad_accum=%d eff_bs=%d",
        cfg.config_name,
        cfg.exp_name,
        cfg.epochs,
        cfg.batch_size,
        cfg.grad_accum_steps,
        cfg.batch_size * cfg.grad_accum_steps,
    )
    if args.print_command:
        print(" ".join(cmd), flush=True)
        return 0

    proc = subprocess.run(cmd, cwd=str(repo_root), env=env)
    return int(proc.returncode)


if __name__ == "__main__":
    sys.exit(main())
