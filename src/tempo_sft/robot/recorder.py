from __future__ import annotations

from collections import deque
import json
import logging
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable

RECORD_HDR = struct.Struct("<QQI")
logger = logging.getLogger("tempo_sft.robot.rec")


def apply_low_priority() -> None:
    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass


class DualMjpegRecorder:
    """Zero-reencode dual-camera raw MJPEG recorder synchronized by monotonic timestamp."""

    def __init__(
        self,
        *,
        cameras: dict[str, Any],
        episode_dir: Path,
        episode_id: str,
        ep_counter: int,
        task_id: int,
        task_label: str,
        prompt: str,
        preroll_ms: int = 100,
    ) -> None:
        self.cameras = cameras
        self.episode_dir = Path(episode_dir)
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.episode_id = str(episode_id)
        self.ep_counter = int(ep_counter)
        self.task_id = int(task_id)
        self.task_label = str(task_label)
        self.prompt = str(prompt)
        self.t0_ns = time.monotonic_ns()
        self.min_receive_ns = self.t0_ns - max(0, int(preroll_ms)) * 1_000_000

        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._event_lock = threading.Lock()
        self._event_fp = open(self.episode_dir / "events.jsonl", "a", encoding="utf-8", buffering=1)
        self.io_error: str | None = None
        self.stats: dict[str, dict[str, Any]] = {
            "head": {"frames": 0, "dropped": 0, "bytes": 0, "first_ns": 0, "last_ns": 0},
            "left_wrist": {"frames": 0, "dropped": 0, "bytes": 0, "first_ns": 0, "last_ns": 0},
        }
        self._write_event(
            {
                "type": "state_change",
                "phase": "running",
                "ep_counter": self.ep_counter,
                "episode_id": self.episode_id,
                "task_id": self.task_id,
                "prompt": self.prompt,
                "mono_ns": self.t0_ns,
                "wall_ns": time.time_ns(),
            }
        )
        self._threads = [
            threading.Thread(
                target=self._capture_loop,
                args=("head", self.episode_dir / "front.mjpgbin"),
                name=f"rec-head-{self.episode_id}",
                daemon=True,
            ),
            threading.Thread(
                target=self._capture_loop,
                args=("left_wrist", self.episode_dir / "wrist.mjpgbin"),
                name=f"rec-wrist-{self.episode_id}",
                daemon=True,
            ),
        ]
        for thread in self._threads:
            thread.start()

    def _write_event(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        try:
            with self._event_lock:
                self._event_fp.write(line)
                self._event_fp.flush()
        except OSError as exc:
            self.io_error = str(exc)
            logger.error("Recorder event write failed (%s): %s", self.episode_id, exc)

    def _capture_loop(self, role: str, out_path: Path) -> None:
        cam = self.cameras.get(role)
        if cam is None:
            return
        last_seq = -1
        fp = None
        try:
            fp = open(out_path, "wb", buffering=256 * 1024)
            frames = 0
            dropped = 0
            total_bytes = 0
            first_ns = 0
            last_ns = 0
            last_flush = time.monotonic()

            while not self.stop_event.is_set():
                batch: list[Any] = []
                with cam.condition:
                    cam.condition.wait_for(
                        lambda: self.stop_event.is_set()
                        or getattr(cam, "error", None) is not None
                        or any(
                            f.sequence > last_seq and (last_seq >= 0 or f.receive_ns >= self.min_receive_ns)
                            for f in cam.frames
                        ),
                        timeout=0.1,
                    )
                    if self.stop_event.is_set() or getattr(cam, "error", None) is not None:
                        break
                    batch = [
                        f
                        for f in cam.frames
                        if f.sequence > last_seq and (last_seq >= 0 or f.receive_ns >= self.min_receive_ns)
                    ]

                for frame in batch:
                    if last_seq >= 0 and frame.sequence > last_seq + 1:
                        dropped += frame.sequence - last_seq - 1
                    last_seq = frame.sequence
                    jpg = frame.jpeg
                    hdr = RECORD_HDR.pack(int(frame.receive_ns), time.time_ns(), len(jpg))
                    fp.write(hdr)
                    fp.write(jpg)
                    frames += 1
                    total_bytes += RECORD_HDR.size + len(jpg)
                    if first_ns == 0:
                        first_ns = int(frame.receive_ns)
                    last_ns = int(frame.receive_ns)

                now = time.monotonic()
                if now - last_flush >= 1.0:
                    fp.flush()
                    last_flush = now

                with self._lock:
                    self.stats[role] = {
                        "frames": frames,
                        "dropped": dropped,
                        "bytes": total_bytes,
                        "first_ns": first_ns,
                        "last_ns": last_ns,
                    }
        except OSError as exc:
            self.io_error = f"{role}: {exc}"
            logger.error("Recorder disk I/O error (%s %s): %s", self.episode_id, role, exc)
        except Exception as exc:
            self.io_error = f"{role}: {exc}"
            logger.error("Recorder capture error (%s %s): %s", self.episode_id, role, exc)
        finally:
            if fp is not None:
                try:
                    fp.flush()
                    fp.close()
                except OSError:
                    pass

    def frame_counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "head": int(self.stats["head"]["frames"]),
                "left_wrist": int(self.stats["left_wrist"]["frames"]),
                "dropped": int(self.stats["head"]["dropped"]) + int(self.stats["left_wrist"]["dropped"]),
            }

    def stop(self, outcome: str) -> dict[str, Any]:
        self.stop_event.set()
        for cam in self.cameras.values():
            cond = getattr(cam, "condition", None)
            if cond is not None:
                try:
                    with cond:
                        cond.notify_all()
                except Exception:
                    pass
        for thread in self._threads:
            thread.join(timeout=2.0)

        t1_ns = time.monotonic_ns()
        with self._lock:
            snap = {k: dict(v) for k, v in self.stats.items()}

        self._write_event(
            {
                "type": "state_change",
                "phase": "idle",
                "ep_counter": self.ep_counter,
                "episode_id": self.episode_id,
                "task_id": self.task_id,
                "outcome": outcome,
                "mono_ns": t1_ns,
                "wall_ns": time.time_ns(),
                "streams": snap,
                "io_error": self.io_error,
            }
        )
        try:
            with self._event_lock:
                self._event_fp.close()
        except OSError:
            pass

        return {
            "episode_id": self.episode_id,
            "ep_counter": self.ep_counter,
            "task_id": self.task_id,
            "outcome": outcome,
            "head_frames": int(snap["head"]["frames"]),
            "wrist_frames": int(snap["left_wrist"]["frames"]),
            "dropped_frames": int(snap["head"]["dropped"]) + int(snap["left_wrist"]["dropped"]),
            "io_error": self.io_error,
        }


class VideoExportWorker:
    """Idle-time background exporter converting raw .mjpgbin pairs to synced H.264 MP4s."""

    def __init__(
        self,
        *,
        session_dir: Path,
        is_idle_fn: Callable[[], bool],
        fps: int = 30,
        crf: int = 18,
        threads: int = 2,
        on_update: Callable[[], None] | None = None,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.videos_dir = self.session_dir / "videos"
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.pause_file = self.session_dir / ".export_pause"
        if self.pause_file.exists():
            self.pause_file.unlink()
        self.is_idle_fn = is_idle_fn
        self.fps = int(fps)
        self.crf = int(crf)
        self.threads = max(1, int(threads))
        self.on_update = on_update

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[dict[str, Any]] = deque()
        self._records: list[dict[str, Any]] = []
        self._paused_for_infer = False
        self._stop = False
        self._worker = threading.Thread(target=self._run, name="tempo-video-export", daemon=True)
        self._worker.start()

    def pause_for_inference(self) -> None:
        with self._cond:
            self._paused_for_infer = True
            self.pause_file.write_text("pause\n", encoding="utf-8")
            for rec in self._records:
                if rec["status"] == "exporting":
                    rec["status"] = "paused"
            self._cond.notify_all()
        if self.on_update is not None:
            self.on_update()

    def resume_after_inference(self) -> None:
        with self._cond:
            if self.pause_file.exists():
                try:
                    self.pause_file.unlink()
                except OSError:
                    pass
            self._paused_for_infer = False
            for rec in self._records:
                if rec["status"] == "paused":
                    rec["status"] = "exporting"
            self._cond.notify_all()
        if self.on_update is not None:
            self.on_update()

    def enqueue(self, job: dict[str, Any]) -> None:
        entry = {
            "episode_id": job["episode_id"],
            "ep_counter": int(job["ep_counter"]),
            "task_id": int(job["task_id"]),
            "task_label": str(job.get("task_label", "")),
            "outcome": str(job["outcome"]),
            "prefix": str(job["prefix"]),
            "episode_dir": str(job["episode_dir"]),
            "duration_s": job.get("duration_s", 0.0),
            "head_frames": int(job.get("head_frames", 0)),
            "wrist_frames": int(job.get("wrist_frames", 0)),
            "status": "queued",
            "combined_name": None,
            "front_name": None,
            "wrist_name": None,
            "max_cam_skew_ms": None,
            "error": None,
        }
        with self._cond:
            self._queue.append(entry)
            self._records.insert(0, entry)
            self._cond.notify_all()
        self._write_manifest()
        if self.on_update is not None:
            self.on_update()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            pending = sum(1 for r in self._records if r["status"] in ("queued", "exporting", "paused"))
            done = sum(1 for r in self._records if r["status"] == "completed")
            failed = sum(1 for r in self._records if r["status"] == "failed")
            return {
                "export_pending": pending,
                "export_done": done,
                "export_failed": failed,
                "export_paused": self._paused_for_infer,
                "episodes": [dict(r) for r in self._records[:24]],
            }

    def _write_manifest(self) -> None:
        with self._lock:
            payload = {"videos_dir": str(self.videos_dir), "episodes": list(self._records)}
        tmp = self.videos_dir / "manifest.json.tmp"
        dst = self.videos_dir / "manifest.json"
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(dst)
        except OSError:
            pass

    def _run_job(self, entry: dict[str, Any]) -> None:
        ep_dir = Path(entry["episode_dir"])
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "tempo_sft.robot.video_export",
            "--episode-dir",
            str(ep_dir),
            "--out-dir",
            str(self.videos_dir),
            "--prefix",
            entry["prefix"],
            "--task-label",
            f"Task {entry['task_id']}",
            "--fps",
            str(self.fps),
            "--crf",
            str(self.crf),
            "--threads",
            str(self.threads),
            "--pause-file",
            str(self.pause_file),
        ]
        child_env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        # 确保即使从源码未安装环境运行时，子进程也能导入 tempo_sft。
        src_root = str(Path(__file__).resolve().parents[2])
        if "PYTHONPATH" not in child_env:
            child_env["PYTHONPATH"] = src_root
        elif src_root not in child_env["PYTHONPATH"]:
            child_env["PYTHONPATH"] = f"{src_root}{os.pathsep}{child_env['PYTHONPATH']}"

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "env": child_env,
        }
        if os.name == "posix":
            popen_kwargs["close_fds"] = True
            popen_kwargs["preexec_fn"] = apply_low_priority

        proc = subprocess.Popen(cmd, **popen_kwargs)
        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError((stderr or stdout or f"exporter exit {proc.returncode}").strip()[-400:])
        last_line = stdout.strip().splitlines()[-1]
        res = json.loads(last_line)
        with self._lock:
            entry["status"] = "completed"
            entry["combined_name"] = res["combined_name"]
            entry["front_name"] = res["front_name"]
            entry["wrist_name"] = res["wrist_name"]
            entry["duration_s"] = res["duration_s"]
            entry["max_cam_skew_ms"] = res["max_cam_skew_ms"]
            entry["error"] = None

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(
                    lambda: (self._stop and not self._queue)
                    or (self._queue and not self._paused_for_infer and self.is_idle_fn()),
                    timeout=0.5,
                )
                if self._stop and not self._queue:
                    return
                if not self._queue or self._paused_for_infer or not self.is_idle_fn():
                    continue
                entry = self._queue.popleft()
                entry["status"] = "paused" if self._paused_for_infer else "exporting"

            if self.on_update is not None:
                self.on_update()

            try:
                self._run_job(entry)
                logger.info(
                    "Exported MP4: %s (duration=%.2fs max_skew=%.1fms)",
                    entry["combined_name"],
                    entry["duration_s"],
                    entry["max_cam_skew_ms"],
                )
            except Exception as exc:
                with self._lock:
                    entry["status"] = "failed"
                    entry["error"] = str(exc)
                logger.error("MP4 export failed (%s): %s", entry["prefix"], exc)

            self._write_manifest()
            if self.on_update is not None:
                self.on_update()

    def close(self, *, wait_pending: bool = True, timeout_s: float = 120.0) -> None:
        self.resume_after_inference()
        with self._cond:
            if not wait_pending:
                self._queue.clear()
            self._stop = True
            self._cond.notify_all()
        self._worker.join(timeout=float(timeout_s))
