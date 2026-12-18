from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from tempo_sft.config import find_repo_root, load_data_config
from tempo_sft.logger import setup_logger

CAM_MAP: dict[str, str] = {
    "observation.images.external": "observation.images.head",
    "observation.images.left": "observation.images.left_wrist",
}
FPS = 30


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def vec_stats(arr: np.ndarray) -> dict:
    values = arr.astype(np.float64)
    return {
        "min": [float(values.min())],
        "max": [float(values.max())],
        "mean": [float(values.mean())],
        "std": [float(values.std())],
        "count": [int(values.size)],
    }


def count_video_frames(path: str) -> tuple[str, int, int, int]:
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        w, h = stream.codec_context.width, stream.codec_context.height
        frames = sum(1 for _ in container.decode(video=0))
    return path, frames, w, h


def merge_datasets(
    src_dir: Path,
    out_dir: Path,
    *,
    workers: int = 8,
    skip_video_check: bool = False,
    log=None,
) -> list[str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not src_dir.is_dir():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {src_dir}. Place task_* LeRobot folders there or pass --src."
        )
    task_dirs = sorted(d for d in src_dir.iterdir() if d.is_dir() and d.name.startswith("task_"))
    if not task_dirs:
        raise ValueError(f"No task_* directories found under {src_dir}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "meta").mkdir(parents=True)
    (out_dir / "data" / "chunk-000").mkdir(parents=True)
    for cam in CAM_MAP.values():
        (out_dir / "videos" / "chunk-000" / cam).mkdir(parents=True)

    info0 = json.loads((task_dirs[0] / "meta" / "info.json").read_text(encoding="utf-8"))
    tasks: list[dict] = []
    episodes_out: list[dict] = []
    stats_out: list[dict] = []
    global_ep = 0
    frame_offset = 0
    t0 = time.time()

    for task_id, td in enumerate(task_dirs):
        info = json.loads((td / "meta" / "info.json").read_text(encoding="utf-8"))
        if info["robot_type"] != "piper" or info["fps"] != FPS:
            raise ValueError(f"Unexpected metadata in {td.name}: robot={info['robot_type']} fps={info['fps']}")
        task_rows = read_jsonl(td / "meta" / "tasks.jsonl")
        if len(task_rows) != 1:
            raise ValueError(f"Expected single task prompt in {td.name}, got {len(task_rows)}")
        text = task_rows[0]["task"].strip()
        tasks.append({"task_index": task_id, "task": text})

        eps = sorted(read_jsonl(td / "meta" / "episodes.jsonl"), key=lambda e: e["episode_index"])
        stats_by_ep = {r["episode_index"]: r for r in read_jsonl(td / "meta" / "episodes_stats.jsonl")}
        n_frames_task = 0

        for ep in eps:
            se = ep["episode_index"]
            table = pq.read_table(td / "data" / "chunk-000" / f"episode_{se:06d}.parquet")
            n = table.num_rows
            if n != ep["length"]:
                raise ValueError(f"{td.name} ep{se}: parquet rows {n} != length {ep['length']}")

            def replace_col(tbl: pa.Table, name: str, arr: np.ndarray) -> pa.Table:
                idx = tbl.column_names.index(name)
                return tbl.set_column(idx, name, pa.array(arr, type=tbl.schema.field(name).type))

            fi = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
            if not (fi == np.arange(n)).all():
                raise ValueError(f"{td.name} ep{se}: frame_index not contiguous 0..{n - 1}")
            idx_new = frame_offset + np.arange(n, dtype=np.int64)
            table = replace_col(table, "episode_index", np.full(n, global_ep, dtype=np.int64))
            table = replace_col(table, "index", idx_new)
            table = replace_col(table, "task_index", np.full(n, task_id, dtype=np.int64))
            pq.write_table(table, out_dir / "data" / "chunk-000" / f"episode_{global_ep:06d}.parquet")

            for cam_src, cam_dst in CAM_MAP.items():
                src_vid = td / "videos" / "chunk-000" / cam_src / f"episode_{se:06d}.mp4"
                if not src_vid.is_file():
                    raise FileNotFoundError(f"Missing source video: {src_vid}")
                link_or_copy(src_vid, out_dir / "videos" / "chunk-000" / cam_dst / f"episode_{global_ep:06d}.mp4")

            row = dict(ep)
            row["episode_index"] = global_ep
            row["tasks"] = [text]
            row["length"] = n
            episodes_out.append(row)

            sr = stats_by_ep[se]["stats"]
            new_stats = {CAM_MAP.get(k, k): v for k, v in sr.items()}
            new_stats["episode_index"] = vec_stats(np.full(n, global_ep))
            new_stats["index"] = vec_stats(idx_new)
            new_stats["task_index"] = vec_stats(np.full(n, task_id))
            stats_out.append({"episode_index": global_ep, "stats": new_stats})

            global_ep += 1
            frame_offset += n
            n_frames_task += n

        if log is not None:
            log.info("Merged task %d: %d episodes, %d frames", task_id, len(eps), n_frames_task)

    info_new = dict(info0)
    info_new["total_episodes"] = global_ep
    info_new["total_frames"] = frame_offset
    info_new["total_tasks"] = len(tasks)
    info_new["total_videos"] = global_ep * len(CAM_MAP)
    info_new["total_chunks"] = 1
    info_new["chunks_size"] = 1000
    info_new["splits"] = {"train": f"0:{global_ep}"}
    info_new["features"] = {CAM_MAP.get(k, k): v for k, v in info0["features"].items()}
    (out_dir / "meta" / "info.json").write_text(json.dumps(info_new, indent=4) + "\n", encoding="utf-8")
    write_jsonl(out_dir / "meta" / "tasks.jsonl", tasks)
    write_jsonl(out_dir / "meta" / "episodes.jsonl", episodes_out)
    write_jsonl(out_dir / "meta" / "episodes_stats.jsonl", stats_out)

    errors: list[str] = []
    tot = 0
    for ep in episodes_out:
        gi = ep["episode_index"]
        tbl = pq.read_table(out_dir / "data" / "chunk-000" / f"episode_{gi:06d}.parquet")
        n = tbl.num_rows
        cols = {c: np.asarray(tbl[c].to_pylist()) for c in ("episode_index", "index", "task_index", "frame_index", "timestamp")}
        if n != ep["length"]:
            errors.append(f"ep{gi}: rows {n} != length {ep['length']}")
        if not (cols["episode_index"] == gi).all():
            errors.append(f"ep{gi}: episode_index column mismatch")
        if not (cols["index"] == tot + np.arange(n)).all():
            errors.append(f"ep{gi}: index column not contiguous")
        if not (cols["frame_index"] == np.arange(n)).all():
            errors.append(f"ep{gi}: frame_index not 0..{n - 1}")
        if np.abs(cols["timestamp"] - cols["frame_index"] / FPS).max() > 1e-3:
            errors.append(f"ep{gi}: timestamp drift exceeds 1ms")
        tot += n

    if not skip_video_check:
        paths = [
            str(out_dir / "videos" / "chunk-000" / cam / f"episode_{ep['episode_index']:06d}.mp4")
            for ep in episodes_out
            for cam in CAM_MAP.values()
        ]
        lengths_by_id = {ep["episode_index"]: ep["length"] for ep in episodes_out}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for path, n, w, h in ex.map(count_video_frames, paths, chunksize=4):
                gi = int(Path(path).stem.split("_")[-1])
                if n != lengths_by_id[gi]:
                    errors.append(f"video ep{gi}: decoded {n} != length {lengths_by_id[gi]}")
                if (w, h) != (640, 480):
                    errors.append(f"video ep{gi}: unexpected resolution {w}x{h}")

    if log is not None:
        elapsed = time.time() - t0
        log.info(
            "Dataset merge completed in %.1fs (%d episodes, %d frames, errors=%d) -> %s",
            elapsed,
            global_ep,
            frame_offset,
            len(errors),
            out_dir,
        )
    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge per-task Piper LeRobot v2.1 folders into piper_tempo_all")
    parser.add_argument("--config", type=Path, default=None, help="Path to data.yaml")
    parser.add_argument("--src", default=None, help="Directory containing task_* folders")
    parser.add_argument("--out", default=None, help="Output merged dataset directory")
    parser.add_argument("--workers", type=int, default=None, help="Parallel video decode workers")
    parser.add_argument("--skip-video-check", action="store_true", default=None, help="Skip PyAV video decode check")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    default_cfg = find_repo_root() / "configs" / "data.yaml"
    cfg_path = args.config if args.config is not None else (default_cfg if default_cfg.is_file() else None)
    cfg = load_data_config(
        cfg_path,
        {
            "raw_dir": args.src,
            "merged_dir": args.out,
            "workers": args.workers,
            "skip_video_check": args.skip_video_check,
            "logging_level": "DEBUG" if args.debug else None,
        },
    )
    log = setup_logger("tempo_sft.merge", cfg.logging_level)
    errors = merge_datasets(
        Path(cfg.raw_dir),
        Path(cfg.merged_dir),
        workers=cfg.workers,
        skip_video_check=cfg.skip_video_check,
        log=log,
    )
    if errors:
        for msg in errors[:20]:
            log.error("Validation error: %s", msg)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
