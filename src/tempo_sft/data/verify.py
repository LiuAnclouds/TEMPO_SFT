from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from tempo_sft.config import find_repo_root, load_train_config
from tempo_sft.logger import setup_logger


def verify_training_pipeline(
    *,
    config_name: str,
    lerobot_home: Path,
    data_root: Path,
    assets_base_dir: Path,
    out_dir: Path,
    batch_size: int = 32,
    num_workers: int = 4,
    log=None,
) -> list[str]:
    os.environ["HF_LEROBOT_HOME"] = str(lerobot_home)
    os.environ["TEMPO_DATA_ROOT"] = str(data_root)
    os.environ.setdefault("LEROBOT_VIDEO_BACKEND", "pyav")

    from PIL import Image
    import openpi.models.tokenizer as _tok
    import openpi.training.config as _config
    import openpi.training.data_loader as _dl

    out_dir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            problems.append(msg)
            if log is not None:
                log.error("FAIL: %s", msg)
        elif log is not None:
            log.debug("PASS: %s", msg)

    cfg = dataclasses.replace(_config.get_config(config_name), assets_base_dir=str(assets_base_dir))
    dcfg = cfg.data.create(cfg.assets_dirs, cfg.model)
    root = Path(lerobot_home) / dcfg.repo_id
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    check(dcfg.norm_stats is not None, "norm_stats loaded")
    check(bool(dcfg.prompt_from_task), "prompt_from_task=True")

    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    tasks = {
        r["task_index"]: r["task"]
        for r in map(json.loads, (root / "meta" / "tasks.jsonl").read_text(encoding="utf-8").splitlines())
    }
    episodes = [
        json.loads(line)
        for line in (root / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lengths = [ep["length"] for ep in episodes]
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    check(len(tasks) == 4 and len(set(tasks.values())) == 4, "4 distinct tasks/prompts")
    check(info["total_frames"] == int(offsets[-1]), f"total_frames == {int(offsets[-1])}")

    raw_ds = _dl.create_torch_dataset(dcfg, cfg.model.action_horizon, cfg.model)
    ds = _dl.transform_dataset(raw_ds, dcfg)
    check(len(ds) == int(offsets[-1]), f"len(dataset) == {len(ds)}")
    tokenizer = _tok.PaligemmaTokenizer(cfg.model.max_token_len)

    task_of_ep = [[t for t, txt in tasks.items() if txt == ep["tasks"][0]][0] for ep in episodes]
    picks = []
    for t in range(4):
        eps = [i for i, tt in enumerate(task_of_ep) if tt == t]
        e0, e1 = eps[0], eps[-1]
        picks.extend([(t, e0, 0), (t, e0, lengths[e0] // 2), (t, e0, lengths[e0] - 1), (t, e1, lengths[e1] // 3)])

    rows = []
    for t, ep_i, f_i in picks:
        gi = int(offsets[ep_i] + f_i)
        raw = raw_ds[gi]
        out = ds[gi]
        prompt_txt = tasks[t]
        check(int(raw["task_index"]) == t and raw["prompt"] == prompt_txt, f"task {t} ep {ep_i} prompt match")
        img = out["image"]
        check(bool(out["image_mask"]["base_0_rgb"]) and bool(out["image_mask"]["left_wrist_0_rgb"]), "cameras active")
        check(not bool(out["image_mask"]["right_wrist_0_rgb"]), "right_wrist masked")
        toks = np.asarray(out["tokenized_prompt"])[np.asarray(out["tokenized_prompt_mask"]).astype(bool)]
        decoded = tokenizer._tokenizer.decode(toks.tolist())
        check(prompt_txt.lower().rstrip(".") in decoded.lower().replace("_", " "), "decoded prompt contains task")
        sam = np.asarray(out["sam2_tokens"])
        check(sam.shape == (64, 256) and bool(np.isfinite(sam).all()), f"sam2_tokens valid {sam.shape}")

        def tile(arr):
            arr = np.asarray(arr)
            if arr.dtype != np.uint8:
                arr = (
                    ((np.clip(arr, -1, 1) + 1) * 127.5).astype(np.uint8)
                    if arr.min() < 0
                    else (np.clip(arr, 0, 1) * 255).astype(np.uint8)
                )
            return np.concatenate(list(arr), axis=1) if arr.ndim == 4 else arr

        rows.append(np.concatenate([tile(img["base_0_rgb"]), tile(img["left_wrist_0_rgb"])], axis=1))

    Image.fromarray(np.concatenate(rows[:8], axis=0)).save(out_dir / "montage_a.png")
    Image.fromarray(np.concatenate(rows[8:], axis=0)).save(out_dir / "montage_b.png")

    bcfg = dataclasses.replace(cfg, batch_size=batch_size, num_workers=num_workers)
    loader = _dl.create_data_loader(bcfg, framework="pytorch", shuffle=True)
    t0 = time.time()
    batches = 0
    for obs, actions in loader:
        batches += 1
        if not bool(np.isfinite(actions.numpy()).all()):
            problems.append(f"non-finite actions in batch {batches}")
        if batches >= 3:
            break
    if log is not None:
        log.info(
            "Verified %d sample frames and %d batches in %.1fs (problems=%d)",
            len(picks),
            batches,
            time.time() - t0,
            len(problems),
        )
    return problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="End-to-end verification of merged LeRobot + SAM2 dataloader pipeline")
    parser.add_argument("--config", type=Path, default=None, help="Path to train.yaml")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/verify"), help="Output directory for montages")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size for loader test")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    default_cfg = find_repo_root() / "configs" / "train.yaml"
    cfg_path = args.config if args.config is not None else (default_cfg if default_cfg.is_file() else None)
    cfg = load_train_config(
        cfg_path,
        {
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "logging_level": "DEBUG" if args.debug else None,
        },
    )
    log = setup_logger("tempo_sft.verify", cfg.logging_level)
    problems = verify_training_pipeline(
        config_name=cfg.config_name,
        lerobot_home=Path(cfg.lerobot_home),
        data_root=Path(cfg.data_root),
        assets_base_dir=Path(cfg.assets_base_dir),
        out_dir=args.out_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        log=log,
    )
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
