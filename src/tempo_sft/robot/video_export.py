from __future__ import annotations

import argparse
import bisect
from fractions import Fraction
import json
from pathlib import Path
import struct
import time
from typing import Any

import av
import cv2
import numpy as np

RECORD_HDR = struct.Struct("<QQI")
GAP_HOLD_NS = 100_000_000


def index_mjpgbin(path: Path) -> list[tuple[int, int, int, int]]:
    entries: list[tuple[int, int, int, int]] = []
    file_size = path.stat().st_size
    with open(path, "rb") as fp:
        pos = 0
        while pos + RECORD_HDR.size <= file_size:
            raw_hdr = fp.read(RECORD_HDR.size)
            if len(raw_hdr) < RECORD_HDR.size:
                break
            mono_ns, wall_ns, size = RECORD_HDR.unpack(raw_hdr)
            data_pos = pos + RECORD_HDR.size
            if size == 0 or data_pos + size > file_size:
                break
            entries.append((mono_ns, wall_ns, data_pos, size))
            pos = data_pos + size
            fp.seek(pos)
    return entries


def pick_frame_index(ts_list: list[int], target_ns: int) -> int:
    pos = bisect.bisect_left(ts_list, target_ns)
    if pos == 0:
        return 0
    if pos >= len(ts_list):
        return len(ts_list) - 1
    prev_ts = ts_list[pos - 1]
    next_ts = ts_list[pos]
    # 相机偶发断流超过 100ms 时优先保持前一帧，避免画面提前跳变。
    if (next_ts - prev_ts) > GAP_HOLD_NS:
        return pos - 1
    if (target_ns - prev_ts) <= (next_ts - target_ns):
        return pos - 1
    return pos


def decode_entry(fp: Any, entry: tuple[int, int, int, int], target_hw: tuple[int, int] = (480, 640)) -> np.ndarray | None:
    _, _, offset, size = entry
    fp.seek(offset)
    buf = np.frombuffer(fp.read(size), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = target_hw
    if img.shape[0] != h or img.shape[1] != w:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return img


def draw_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x2 = min(out.shape[1] - 8, 22 + tw)
    cv2.rectangle(out, (10, 10), (x2, 20 + th + 6), (18, 22, 28), -1)
    cv2.putText(out, text, (16, 15 + th), font, scale, (245, 248, 252), thickness, cv2.LINE_AA)
    return out


def open_h264_writer(out_path: Path, width: int, height: int, fps: int, crf: int, threads: int) -> tuple[Any, Any]:
    container = av.open(str(out_path), mode="w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.codec_context.time_base = Fraction(1, fps)
    stream.codec_context.thread_count = max(1, int(threads))
    stream.options = {"crf": str(crf), "preset": "veryfast"}
    return container, stream


def write_bgr_frame(container: Any, stream: Any, img_bgr: np.ndarray, pts: int, fps: int) -> None:
    vf = av.VideoFrame.from_ndarray(img_bgr, format="bgr24")
    vf.pts = pts
    vf.time_base = Fraction(1, fps)
    for pkt in stream.encode(vf):
        container.mux(pkt)


def close_writer(container: Any, stream: Any) -> None:
    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()


def wait_while_paused(pause_file: Path | None) -> None:
    if pause_file is None:
        return
    while pause_file.exists():
        time.sleep(0.05)


def export_episode_videos(
    *,
    episode_dir: Path,
    out_dir: Path,
    prefix: str,
    task_label: str = "",
    fps: int = 30,
    crf: int = 18,
    threads: int = 2,
    pause_file: Path | None = None,
    labels: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    front_path = episode_dir / "front.mjpgbin"
    wrist_path = episode_dir / "wrist.mjpgbin"
    front_entries = index_mjpgbin(front_path)
    wrist_entries = index_mjpgbin(wrist_path)
    if not front_entries or not wrist_entries:
        raise RuntimeError(f"Empty MJPEG stream(s): front={len(front_entries)}, wrist={len(wrist_entries)}")

    front_ts = [e[0] for e in front_entries]
    wrist_ts = [e[0] for e in wrist_entries]
    t_start = max(front_ts[0], wrist_ts[0])
    t_end = min(front_ts[-1], wrist_ts[-1])
    if t_end <= t_start:
        raise RuntimeError("No overlapping time span between head and wrist camera streams")

    duration_ns = t_end - t_start
    num_frames = int((duration_ns * fps) // 1_000_000_000) + 1
    if num_frames < 2:
        raise RuntimeError(f"Too few synchronized frames ({num_frames}) to export MP4")

    comb_path = out_dir / f"{prefix}_front_wrist.mp4"
    f_path = out_dir / f"{prefix}_front.mp4"
    w_path = out_dir / f"{prefix}_wrist.mp4"

    head_title = f"HEAD | {task_label}" if task_label else "HEAD"
    wrist_title = "WRIST"

    comb_c, comb_s = open_h264_writer(comb_path, 1280, 480, fps, crf, threads)
    f_c, f_s = open_h264_writer(f_path, 640, 480, fps, crf, threads)
    w_c, w_s = open_h264_writer(w_path, 640, 480, fps, crf, threads)

    last_f_idx = -1
    last_w_idx = -1
    last_f_img = np.zeros((480, 640, 3), dtype=np.uint8)
    last_w_img = np.zeros((480, 640, 3), dtype=np.uint8)
    dup_f = 0
    dup_w = 0
    max_skew_ms = 0.0

    try:
        with open(front_path, "rb") as front_fp, open(wrist_path, "rb") as wrist_fp:
            for k in range(num_frames):
                wait_while_paused(pause_file)
                t_k = t_start + (k * 1_000_000_000) // fps
                fi = pick_frame_index(front_ts, t_k)
                wi = pick_frame_index(wrist_ts, t_k)

                if fi != last_f_idx:
                    img = decode_entry(front_fp, front_entries[fi])
                    if img is not None:
                        last_f_img = img
                    last_f_idx = fi
                elif k > 0:
                    dup_f += 1

                if wi != last_w_idx:
                    img = decode_entry(wrist_fp, wrist_entries[wi])
                    if img is not None:
                        last_w_img = img
                    last_w_idx = wi
                elif k > 0:
                    dup_w += 1

                skew_ms = abs(front_ts[fi] - wrist_ts[wi]) / 1e6
                if skew_ms > max_skew_ms:
                    max_skew_ms = skew_ms

                write_bgr_frame(f_c, f_s, last_f_img, k, fps)
                write_bgr_frame(w_c, w_s, last_w_img, k, fps)
                left_img = draw_label(last_f_img, head_title) if labels else last_f_img
                right_img = draw_label(last_w_img, wrist_title) if labels else last_w_img
                comb_img = np.concatenate([left_img, right_img], axis=1)
                write_bgr_frame(comb_c, comb_s, comb_img, k, fps)
    finally:
        close_writer(comb_c, comb_s)
        close_writer(f_c, f_s)
        close_writer(w_c, w_s)

    summary = {
        "prefix": prefix,
        "combined": str(comb_path),
        "combined_name": comb_path.name,
        "front": str(f_path),
        "front_name": f_path.name,
        "wrist": str(w_path),
        "wrist_name": w_path.name,
        "raw_front_frames": len(front_entries),
        "raw_wrist_frames": len(wrist_entries),
        "frames": num_frames,
        "duration_s": round(num_frames / float(fps), 2),
        "dup_front": dup_f,
        "dup_wrist": dup_w,
        "max_cam_skew_ms": round(max_skew_ms, 1),
    }
    (episode_dir / "export_result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export synced dual-view H.264 MP4s from raw .mjpgbin streams")
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--task-label", default="")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--pause-file", default="")
    parser.add_argument("--no-labels", action="store_true")
    args = parser.parse_args(argv)

    pause_path = Path(args.pause_file) if args.pause_file else None
    result = export_episode_videos(
        episode_dir=args.episode_dir,
        out_dir=args.out_dir,
        prefix=args.prefix,
        task_label=args.task_label,
        fps=args.fps,
        crf=args.crf,
        threads=args.threads,
        pause_file=pause_path,
        labels=not args.no_labels,
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
