from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from tempo_sft.config import find_repo_root, load_data_config
from tempo_sft.logger import setup_logger

HEAD_KEY = "observation.images.head"


def read_video_rgb(mp4: Path) -> np.ndarray:
    import av

    with av.open(str(mp4)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    if not frames:
        raise RuntimeError(f"Empty video: {mp4}")
    return np.stack(frames, axis=0)


def load_episode_meta(root: Path) -> list[dict]:
    lines = (root / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    eps = [json.loads(line) for line in lines if line.strip()]
    eps.sort(key=lambda item: item["episode_index"])
    return eps


def precompute_dataset_sam2(
    *,
    dataset_root: Path,
    cache_dir: Path,
    sam2_repo: Path,
    sam2_ckpt: Path,
    device: str = "cuda:0",
    start: int = 0,
    end: int | None = None,
    log=None,
) -> int:
    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"Merged dataset not found: {dataset_root}. Run tempo-merge first or pass --root."
        )

    import pyarrow.parquet as pq
    import torch

    from tempo_sft.data.sam2_encoder import (
        LATENT_DIM,
        LATENT_GRID,
        build_sam2_tiny,
        preprocess_video_to_sam2_input,
        stream_extract,
    )

    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    if log is not None:
        log.info("Loading SAM2.1-tiny onto %s", device)
    model = build_sam2_tiny(device=device, sam2_repo=sam2_repo, sam2_ckpt=sam2_ckpt)

    eps = load_episode_meta(dataset_root)
    processed = 0
    t_all = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for ep in eps:
            ep_idx = int(ep["episode_index"])
            if ep_idx < start or (end is not None and ep_idx >= end):
                continue
            out_npz = cache_dir / f"episode_{ep_idx:06d}.npz"
            if out_npz.exists():
                continue

            mp4 = dataset_root / "videos" / "chunk-000" / HEAD_KEY / f"episode_{ep_idx:06d}.mp4"
            pq_path = dataset_root / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
            t_ep = time.time()

            video = read_video_rgb(mp4)
            t_vid = video.shape[0]
            tbl = pq.read_table(pq_path, columns=["frame_index", "action", "observation.state"])
            if tbl.num_rows != t_vid or t_vid != ep["length"]:
                raise RuntimeError(f"Episode {ep_idx} length mismatch: video={t_vid}, pq={tbl.num_rows}")

            actions = np.stack(tbl["action"].to_pylist()).astype(np.float32)
            states = np.stack(tbl["observation.state"].to_pylist()).astype(np.float32)
            imgs = preprocess_video_to_sam2_input(video, device=device)
            lats = stream_extract(model, imgs, grid=LATENT_GRID, use_full_frame_mask=True)
            del imgs
            torch.cuda.empty_cache()

            tokens = np.ascontiguousarray(
                lats.numpy().astype(np.float32).transpose(0, 2, 3, 1).reshape(t_vid, LATENT_GRID * LATENT_GRID, LATENT_DIM)
            )
            sidecar = cache_dir / f"episode_{ep_idx:06d}.lat.npy"
            tmp_sidecar = cache_dir / f"episode_{ep_idx:06d}.lat.tmp.npy"
            np.save(tmp_sidecar, tokens)
            tmp_sidecar.replace(sidecar)

            tmp_npz = cache_dir / f"episode_{ep_idx:06d}.tmp.npz"
            np.savez(
                tmp_npz,
                action=actions,
                state=states,
                ep_idx=np.int32(ep_idx),
                ep_len=np.int32(t_vid),
            )
            tmp_npz.replace(out_npz)
            processed += 1
            if log is not None and processed % 10 == 0:
                log.info("Encoded episode %06d (%d frames in %.2fs)", ep_idx, t_vid, time.time() - t_ep)

    if log is not None:
        log.info("Precomputed SAM2 tokens for %d episode(s) in %.1fs -> %s", processed, time.time() - t_all, cache_dir)
    return processed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Precompute SAM2.1-tiny latent sidecars (.lat.npy/.npz)")
    parser.add_argument("--config", type=Path, default=None, help="Path to data.yaml")
    parser.add_argument("--root", default=None, help="Merged LeRobot dataset directory")
    parser.add_argument("--cache", default=None, help="Output SAM2 cache directory")
    parser.add_argument("--device", default=None, help="CUDA device (e.g. cuda:0)")
    parser.add_argument("--start", type=int, default=0, help="Start episode index")
    parser.add_argument("--end", type=int, default=None, help="End episode index (exclusive)")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    default_cfg = find_repo_root() / "configs" / "data.yaml"
    cfg_path = args.config if args.config is not None else (default_cfg if default_cfg.is_file() else None)
    cfg = load_data_config(
        cfg_path,
        {
            "merged_dir": args.root,
            "sam2_cache_dir": args.cache,
            "device": args.device,
            "logging_level": "DEBUG" if args.debug else None,
        },
    )
    log = setup_logger("tempo_sft.precompute", cfg.logging_level)
    precompute_dataset_sam2(
        dataset_root=Path(cfg.merged_dir),
        cache_dir=Path(cfg.sam2_cache_dir),
        sam2_repo=Path(cfg.sam2_repo),
        sam2_ckpt=Path(cfg.sam2_ckpt),
        device=cfg.device,
        start=args.start,
        end=args.end,
        log=log,
    )


if __name__ == "__main__":
    main()
