from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys

from tempo_sft.config import find_repo_root, load_server_config
from tempo_sft.logger import setup_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-GPU WebSocket inference server for pi05_piper_tempo")
    parser.add_argument("--config", type=Path, default=None, help="Path to server.yaml")
    parser.add_argument("--checkpoint", default=None, help="Model checkpoint directory")
    parser.add_argument("--host", default=None, help="WebSocket bind host")
    parser.add_argument("--port", type=int, default=None, help="WebSocket bind port")
    parser.add_argument("--sampling-steps", type=int, default=None, help="Flow-matching denoising steps")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    default_cfg = find_repo_root() / "configs" / "server.yaml"
    cfg_path = args.config if args.config is not None else (default_cfg if default_cfg.is_file() else None)
    cfg = load_server_config(
        cfg_path,
        {
            "checkpoint": args.checkpoint,
            "host": args.host,
            "port": args.port,
            "sampling_steps": args.sampling_steps,
            "logging_level": "DEBUG" if args.debug else None,
        },
    )
    if cfg.sampling_steps <= 0 or cfg.sam_batch_size <= 0:
        raise ValueError("sampling_steps and sam_batch_size must be positive integers")

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    setup_logger("tempo_sft.server", cfg.logging_level)

    import cv2
    import torch
    from tempo_sft.server.service import run_server

    cv2.setNumThreads(1)
    torch.set_num_threads(8)
    asyncio.run(run_server(cfg))


if __name__ == "__main__":
    main()
