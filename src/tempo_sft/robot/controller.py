from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any
import uuid

import numpy as np
from websockets.sync.client import connect

from openpi_client import msgpack_numpy
from tempo_sft.config import TASK_SHORT_LABELS
from .hardware import FPS, TempoRobotHardware
from .keys import KeyCommand, KeyReader, TASK_KEY_TO_ID, print_inline_keybar, use_ansi_color
from .recorder import DualMjpegRecorder, VideoExportWorker
from .runtime import TempoRuntime

logger = logging.getLogger("tempo_sft.robot.ctrl")


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    key: str
    short_label: str
    prompt: str


def build_task_catalog(cfg: dict[str, Any]) -> list[TaskSpec]:
    tasks = cfg.get("tasks", {})
    specs: list[TaskSpec] = []
    for key, task_id in sorted(TASK_KEY_TO_ID.items(), key=lambda kv: kv[1]):
        prompt = tasks.get(str(task_id)) or (cfg.get("prompt") if task_id == 0 else "")
        if not prompt:
            raise KeyError(f"Task {task_id} prompt missing from robot configuration")
        specs.append(
            TaskSpec(
                task_id=task_id,
                key=key,
                short_label=TASK_SHORT_LABELS.get(task_id, f"Task {task_id}"),
                prompt=str(prompt),
            )
        )
    return specs


class EpisodePolicyClient:
    """Single-episode WebSocket policy client exchanging msgpack observations and action chunks."""

    def __init__(self, server_url: str, *, open_timeout_s: float = 5.0, ping_timeout_s: float = 30.0) -> None:
        self.server_url = str(server_url)
        self._packer = msgpack_numpy.Packer()
        self._ws_lock = threading.Lock()
        self._closed = False
        self._ws = connect(
            self.server_url,
            compression=None,
            max_size=None,
            open_timeout=float(open_timeout_s),
            ping_timeout=float(ping_timeout_s),
        )
        try:
            self._metadata = msgpack_numpy.unpackb(self._ws.recv())
        except Exception:
            self.close()
            raise

    def get_server_metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("Policy connection closed")
        data = self._packer.pack(obs)
        self._ws.send(data)
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Inference server error:\n{response}")
        return msgpack_numpy.unpackb(response)

    def close(self) -> None:
        with self._ws_lock:
            self._closed = True
            ws = self._ws
            self._ws = None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass


def probe_server_metadata(server_url: str, timeout_s: float = 5.0) -> dict[str, Any]:
    client = EpisodePolicyClient(server_url, open_timeout_s=timeout_s)
    try:
        meta = client.get_server_metadata()
    finally:
        client.close()
    return meta


class TempoConsoleController:
    """Interactive 4-task real-robot execution controller shared by terminal hotkeys and Web UI."""

    def __init__(
        self,
        *,
        hw: TempoRobotHardware,
        cfg: dict[str, Any],
        exporter: VideoExportWorker | None,
        session_dir: Path,
        web_bridge: Any = None,
        policy_client_cls: Any = EpisodePolicyClient,
        auto_record: bool = True,
    ) -> None:
        self.hw = hw
        self.cfg = cfg
        self.exporter = exporter
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.web_bridge = web_bridge
        self.policy_client_cls = policy_client_cls
        self.tasks = build_task_catalog(cfg)
        self.task_by_id = {t.task_id: t for t in self.tasks}
        self.color = use_ansi_color()

        self.phase_lock = threading.Lock()
        self.phase = "idle"
        self.auto_record = bool(auto_record)
        self.ep_counter = 0
        self.current_episode_id = ""
        self.current_task_id: int | None = None
        self.stop_event = threading.Event()
        self._keys: KeyReader | None = None
        self._pending_outcome: str | None = None
        self._pending_quit = False
        self._move_cancel = False

        self.total_runs = 0
        self.total_success = 0
        self.total_fail = 0
        self._sync_web(phase="idle", phase_label="Idle (ready)", recording=False)

    def is_idle(self) -> bool:
        with self.phase_lock:
            return self.phase == "idle"

    def request_quit(self) -> None:
        self._pending_outcome = self._pending_outcome or "interrupted"
        self._pending_quit = True
        self._move_cancel = True
        self.stop_event.set()
        if self.web_bridge is not None:
            self.web_bridge.push_key("q")

    def _set_phase(self, phase: str, **web_kwargs: Any) -> None:
        with self.phase_lock:
            self.phase = phase
        self._sync_web(phase=phase, **web_kwargs)

    def _sync_web(self, **kwargs: Any) -> None:
        if self.web_bridge is None:
            return
        export_stats = self.exporter.stats() if self.exporter is not None else {}
        payload: dict[str, Any] = {
            "auto_record": self.auto_record,
            "total_runs": self.total_runs,
            "total_success": self.total_success,
            "total_fail": self.total_fail,
        }
        payload.update(export_stats)
        payload.update(kwargs)
        self.web_bridge.update(**payload)

    def _poll_cmd(self) -> KeyCommand | None:
        return None if self._keys is None else self._keys.poll()

    def _wait_future_with_keys(
        self,
        fut: Future[Any],
        runtime: TempoRuntime,
        *,
        recorder: DualMjpegRecorder | None = None,
    ) -> bool:
        last_rec_sync = time.monotonic()
        while not fut.done():
            self._drain_running_keys()
            if self.stop_event.is_set() or self._pending_outcome is not None or runtime.stop.is_set():
                return False
            if recorder is not None and time.monotonic() - last_rec_sync >= 0.25:
                self._sync_web(rec_frames=recorder.frame_counts())
                last_rec_sync = time.monotonic()
            time.sleep(0.005)
        return True

    def _handle_running_cmd(self, cmd: KeyCommand) -> None:
        if cmd.key in ("space", "c", "f", "x"):
            if cmd.episode_id and cmd.episode_id != self.current_episode_id:
                logger.warning("Ignored stale key [%s] for episode %s", cmd.key, cmd.episode_id)
                return
            mapping = {
                "space": "stopped",
                "c": "success",
                "f": "failure",
                "x": "discarded",
            }
            if self._pending_outcome is None:
                self._pending_outcome = mapping[cmd.key]
        elif cmd.key == "q":
            self._pending_outcome = self._pending_outcome or "interrupted"
            self._pending_quit = True
            self.stop_event.set()

    def _drain_running_keys(self) -> None:
        while self._pending_outcome is None and not self.stop_event.is_set():
            cmd = self._poll_cmd()
            if cmd is None:
                break
            self._handle_running_cmd(cmd)

    def run_episode(self, task: TaskSpec) -> None:
        if self.exporter is not None:
            self.exporter.pause_for_inference()

        self.ep_counter += 1
        ts_tag = datetime.now().strftime("%H%M%S")
        ep_num = self.ep_counter
        ep_id = f"task{task.task_id}_ep{ep_num:02d}_{ts_tag}_{uuid.uuid4().hex[:4]}"
        self.current_episode_id = ep_id
        self.current_task_id = task.task_id
        self._pending_outcome = None
        ep_t0 = time.monotonic()

        self._set_phase(
            "starting",
            phase_label=f"Starting Task {task.task_id}...",
            ep_t0=ep_t0,
            ep_counter=ep_num,
            episode_id=ep_id,
            task_id=task.task_id,
            task_label=task.short_label,
            prompt=task.prompt,
            recording=self.auto_record,
            chunk_id=0,
            executed_actions=0,
            last_rtt_ms=None,
            last_policy_ms=None,
            sam_frame_id=None,
            sam_lag_ms=None,
            outcome=None,
            rec_frames={"head": 0, "left_wrist": 0, "dropped": 0},
        )
        logger.info("Episode %02d starting | Task %d (%s)", ep_num, task.task_id, task.short_label)

        task_cfg = dict(self.cfg)
        task_cfg["prompt"] = task.prompt

        ep_dir = self.session_dir / "episodes" / ep_id
        ep_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = ep_dir / "chunks.jsonl"

        policy = None
        recorder: DualMjpegRecorder | None = None
        runtime: TempoRuntime | None = None
        pool: ThreadPoolExecutor | None = None
        jobs: list[Future[Any]] = []
        control_job: Future[Any] | None = None
        obs_fut: Future[Any] | None = None
        infer_fut: Future[Any] | None = None

        try:
            policy = self.policy_client_cls(task_cfg["server_url"])
            meta = policy.get_server_metadata()
            if meta.get("action_shape") != [16, 7] or meta.get("fps") != FPS:
                raise RuntimeError(f"Server contract mismatch: {meta}")

            if self.auto_record:
                recorder = DualMjpegRecorder(
                    cameras=self.hw.cameras,
                    episode_dir=ep_dir,
                    episode_id=ep_id,
                    ep_counter=ep_num,
                    task_id=task.task_id,
                    task_label=task.short_label,
                    prompt=task.prompt,
                )

            runtime = TempoRuntime(task_cfg, self.hw)
            self.hw.begin_episode()
            pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix=f"ep{ep_num}")
            capture_job = pool.submit(runtime.capture_observations)
            control_job = pool.submit(runtime.control_actions)
            motion_job = pool.submit(runtime.stream_memory, meta["session"])
            jobs = [capture_job, control_job, motion_job]

            for job in jobs:
                def on_done(f: Future[Any], rt: TempoRuntime = runtime) -> None:
                    err = None if f.cancelled() else f.exception()
                    if err is not None:
                        logger.error("Runtime worker failed: %s", err)
                        rt.stop.set()
                        with rt.condition:
                            rt.condition.notify_all()

                job.add_done_callback(on_done)

            self._set_phase(
                "running",
                phase_label=f"Task {task.task_id} · {task.short_label}",
                recording=self.auto_record,
                rec_frames=recorder.frame_counts() if recorder else {"head": 0, "left_wrist": 0, "dropped": 0},
            )
            print_inline_keybar(
                phase="running",
                task_id=task.task_id,
                auto_record=self.auto_record,
                color=self.color,
            )

            session_id = meta["session"]
            chunk_idx = 0
            while not self.stop_event.is_set() and self._pending_outcome is None and not runtime.stop.is_set():
                obs_fut = pool.submit(runtime.observation)
                if not self._wait_future_with_keys(obs_fut, runtime, recorder=recorder):
                    break
                try:
                    request, stamp, record = obs_fut.result()
                except Exception as exc:
                    if not runtime.stop.is_set():
                        logger.error("Observation collection failed: %s", exc)
                        self._pending_outcome = self._pending_outcome or "error"
                    break
                obs_fut = None

                request["session"] = session_id
                t_req = time.monotonic()
                infer_fut = pool.submit(policy.infer, request)
                if not self._wait_future_with_keys(infer_fut, runtime, recorder=recorder):
                    break
                try:
                    result = infer_fut.result()
                except Exception as exc:
                    logger.error("Inference request failed: %s", exc)
                    self._pending_outcome = self._pending_outcome or "error"
                    break
                infer_fut = None
                t_recv = time.monotonic()

                if (
                    result["session"] != session_id
                    or result["frame_id"] != request["frame_id"]
                    or result["observation_stamp"] != stamp
                    or result["camera_sequences"] != record["camera_sequences"]
                ):
                    logger.error("Inference response mismatched observation")
                    self._pending_outcome = "error"
                    break

                actions = np.asarray(result["actions"], dtype=np.float32)
                if actions.shape != (16, 7) or not np.isfinite(actions).all():
                    raise ValueError(f"Invalid action chunk received: {actions.shape}")

                rtt_ms = 1000.0 * (t_recv - t_req)
                policy_ms = float(result["policy_timing"]["infer_ms"])
                sam_lag_ms = (record["camera_receive_ns"]["head"] / 1e9 - result["sam_stamp"]) * 1000.0

                chunk_info = None
                chunk_serial = runtime.schedule(actions)
                while not self.stop_event.is_set() and self._pending_outcome is None and not runtime.stop.is_set():
                    self._drain_running_keys()
                    if self.stop_event.is_set() or self._pending_outcome is not None or runtime.stop.is_set():
                        break
                    with runtime.condition:
                        if runtime.completed_chunk >= chunk_serial:
                            chunk_info = runtime.completed_chunk_info.copy()
                            break
                        runtime.condition.wait(timeout=0.005)
                if chunk_info is None:
                    break

                chunk_record = {
                    "chunk_idx": chunk_idx,
                    "episode_id": ep_id,
                    "task_id": task.task_id,
                    "frame_id": request["frame_id"],
                    "sam_frame_id": result["sam_frame_id"],
                    "sam_image_lag_ms": round(sam_lag_ms, 1),
                    "roundtrip_ms": round(rtt_ms, 1),
                    "policy_ms": round(policy_ms, 1),
                    "executed": runtime.executed,
                }
                with open(chunks_path, "a", encoding="utf-8") as cf:
                    cf.write(json.dumps(chunk_record) + "\n")

                self._sync_web(
                    chunk_id=chunk_idx + 1,
                    executed_actions=runtime.executed,
                    last_rtt_ms=round(rtt_ms, 1),
                    last_policy_ms=round(policy_ms, 1),
                    sam_frame_id=int(result["sam_frame_id"]),
                    sam_lag_ms=round(sam_lag_ms, 1),
                    rec_frames=recorder.frame_counts() if recorder else {"head": 0, "left_wrist": 0, "dropped": 0},
                )
                logger.info(
                    "Task %d | chunk=%d frame=%d sam=%d policy=%.1fms rtt=%.1fms exec=%d",
                    task.task_id,
                    chunk_idx,
                    request["frame_id"],
                    result["sam_frame_id"],
                    policy_ms,
                    rtt_ms,
                    runtime.executed,
                )

                runtime.observation_after = chunk_info["completed_at"]
                chunk_idx += 1

        except Exception as exc:
            self._pending_outcome = self._pending_outcome or "error"
            logger.exception("Episode failed (%s): %s", ep_id, exc)
        finally:
            outcome = self._pending_outcome or ("interrupted" if self.stop_event.is_set() else "stopped")
            self._set_phase("stopping", phase_label=f"Stopping ({outcome})...", recording=False, outcome=outcome)

            self.hw.revoke_policy_send()
            if runtime is not None:
                runtime.stop.set()
                with runtime.condition:
                    runtime.condition.notify_all()

            if control_job is not None:
                try:
                    control_job.result(timeout=0.5)
                except Exception:
                    pass

            try:
                self.hw.hold_position()
            except Exception as exc:
                logger.warning("hold_position warning: %s", exc)

            if runtime is not None:
                runtime.close_motion_ws()
            for job in jobs:
                if job is control_job:
                    continue
                try:
                    job.result(timeout=1.5)
                except Exception:
                    pass

            for pending_fut in (obs_fut, infer_fut):
                if pending_fut is not None and not pending_fut.done():
                    try:
                        pending_fut.result(timeout=1.0)
                    except Exception:
                        pass
            if policy is not None:
                policy.close()
            for pending_fut in (obs_fut, infer_fut):
                if pending_fut is not None and not pending_fut.done():
                    try:
                        pending_fut.result(timeout=0.5)
                    except Exception:
                        pass
            if pool is not None:
                pool.shutdown(wait=False)

            rec_summary = None
            if recorder is not None:
                rec_summary = recorder.stop(outcome)

            if outcome == "success":
                self.total_runs += 1
                self.total_success += 1
            elif outcome in ("failure", "stopped", "interrupted", "error"):
                self.total_runs += 1
                if outcome == "failure":
                    self.total_fail += 1

            dur_s = round(max(0.0, time.monotonic() - ep_t0), 2)
            ep_meta = {
                "episode_id": ep_id,
                "ep_counter": ep_num,
                "task_id": task.task_id,
                "task_label": task.short_label,
                "prompt": task.prompt,
                "outcome": outcome,
                "duration_s": dur_s,
                "executed_actions": runtime.executed if runtime is not None else 0,
                "recording": rec_summary,
            }
            try:
                (ep_dir / "episode_meta.json").write_text(
                    json.dumps(ep_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            except OSError:
                pass

            if (
                self.exporter is not None
                and rec_summary is not None
                and outcome != "discarded"
                and rec_summary["head_frames"] > 1
                and rec_summary["wrist_frames"] > 1
            ):
                prefix = f"ep{ep_num:02d}_task{task.task_id}_{outcome}_{ts_tag}"
                self.exporter.enqueue(
                    {
                        "episode_id": ep_id,
                        "ep_counter": ep_num,
                        "task_id": task.task_id,
                        "task_label": task.short_label,
                        "outcome": outcome,
                        "prefix": prefix,
                        "episode_dir": str(ep_dir),
                        "duration_s": dur_s,
                        "head_frames": rec_summary["head_frames"],
                        "wrist_frames": rec_summary["wrist_frames"],
                    }
                )

            self.current_episode_id = ""
            self.current_task_id = None
            self._pending_outcome = None

            self._set_phase("idle", ep_t0=None, phase_label=f"Stopped ({outcome})", ep_elapsed_s=dur_s)

            if self.exporter is not None:
                self.exporter.resume_after_inference()

            if self._pending_quit:
                self.stop_event.set()

    def _run_home_move(self) -> None:
        self._move_cancel = False
        self._set_phase("moving", phase_label="Returning smoothly to initial pose...")
        print_inline_keybar(phase="moving", auto_record=self.auto_record, color=self.color)

        def check_cancel() -> bool:
            cmd = self._poll_cmd()
            if cmd is not None:
                if cmd.key in ("space", "x"):
                    self._move_cancel = True
                elif cmd.key == "q":
                    self._move_cancel = True
                    self.stop_event.set()
            return self._move_cancel or self.stop_event.is_set()

        try:
            safety = self.cfg.get("safety", {})
            completed = self.hw.smooth_move_to(
                self.hw.initial_pose,
                stop_event=self.stop_event,
                cancel_check=check_cancel,
                max_deg_s=float(safety.get("return_home_deg_s", 25.0)),
                max_grip_m_s=float(safety.get("return_home_gripper_m_s", 0.04)),
            )
            if completed:
                logger.info("Smooth return home completed")
            else:
                logger.warning("Return home canceled cleanly; holding current pose")
            self._set_phase("idle", phase_label="Idle (home ready)" if completed else "Idle (home canceled)")
        except Exception as exc:
            logger.error("Return home error: %s", exc)
            self._set_phase("idle", phase_label=f"Home error: {exc}")

    def run_idle_until_action(self) -> TaskSpec | None:
        print_inline_keybar(phase=self.phase, auto_record=self.auto_record, color=self.color)
        while not self.stop_event.is_set():
            cmd = self._poll_cmd()
            if cmd is None:
                time.sleep(0.01)
                continue

            if cmd.key == "q":
                self.stop_event.set()
                return None

            if cmd.key in TASK_KEY_TO_ID:
                return self.task_by_id[TASK_KEY_TO_ID[cmd.key]]

            if cmd.key == "v":
                self.auto_record = not self.auto_record
                logger.info("Auto dual-view recording toggled: %s", "ON" if self.auto_record else "OFF")
                self._sync_web(phase="idle", phase_label="Idle (ready)")
                print_inline_keybar(phase="idle", auto_record=self.auto_record, color=self.color)
            elif cmd.key == "r":
                self._run_home_move()
                print_inline_keybar(phase=self.phase, auto_record=self.auto_record, color=self.color)
        return None

    def run(self) -> None:
        key_queue = self.web_bridge.key_queue if self.web_bridge is not None else None
        with KeyReader(key_queue) as keys:
            self._keys = keys
            try:
                while not self.stop_event.is_set():
                    next_task = self.run_idle_until_action()
                    if next_task is None:
                        break
                    self.run_episode(next_task)
            finally:
                self._keys = None
