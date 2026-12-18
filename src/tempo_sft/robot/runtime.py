from __future__ import annotations

from collections import OrderedDict, deque
import threading
import time
from typing import Any

import cv2
import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from openpi_client import msgpack_numpy

FPS = 30


def encode_policy_frame(image_bgr: np.ndarray, max_side: int, quality: int) -> bytes:
    if max_side:
        h, w = image_bgr.shape[:2]
        scale = max(w, h) / float(max_side)
        if scale > 1.0:
            new_w = max(1, int(round(w / scale)))
            new_h = max(1, int(round(h / scale)))
            image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Policy JPEG encoding failed")
    return data.tobytes()


def action_summary(actions) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(actions, dtype=np.float32).reshape(-1, 7)[-300:]
    window = np.zeros((300, 7), dtype=np.float32)
    valid = np.zeros(300, dtype=bool)
    if len(values):
        window[-len(values) :] = values
        valid[-len(values) :] = True
    return window.reshape(10, 30, 7).mean(axis=1), ~valid.reshape(10, 30).any(axis=1)


class TempoRuntime:
    def __init__(self, cfg: dict[str, Any], robot: Any) -> None:
        self.cfg = cfg
        self.robot = robot
        self.stop = threading.Event()
        self.condition = threading.Condition()
        self.records: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self.first_record: dict[str, Any] | None = None
        self.actions: OrderedDict[int, tuple[int, np.ndarray]] = OrderedDict()
        self.action_samples: deque[tuple[int, np.ndarray | None]] = deque(maxlen=301)
        self.tick = -1
        self.start = time.monotonic()
        self.chunk_end_tick: int | None = None
        self.chunk_serial = 0
        self.completed_chunk = 0
        self.completed_chunk_info: dict[str, Any] | None = None
        self.chunk_start_tick: int | None = None
        self.chunk_lateness_ms: list[float] = []
        self.chunk_action_ticks: list[int] = []
        self.chunk_consume_times: list[float] = []
        self.chunk_send_times: list[float] = []
        self.chunk_consumed = 0
        self.observation_after = self.start
        self.scheduled = 0
        self.executed = 0
        self.control_hz = float(cfg["control_hz"])
        self.control_tick = -1
        self._motion_lock = threading.Lock()
        self._motion_ws: Any = None

    def close_motion_ws(self) -> None:
        with self._motion_lock:
            ws = self._motion_ws
            self._motion_ws = None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def capture_observations(self) -> None:
        frame_id = 0
        step_seconds = 1.0 / FPS
        deadline = self.start
        while not self.stop.is_set():
            self.stop.wait(max(0.0, deadline - time.monotonic()))
            if self.stop.is_set():
                break
            tick_started = time.monotonic()
            state, images, sample_info = self.robot.sample()
            with self.condition:
                self.tick = frame_id
                record = {
                    "frame_id": frame_id,
                    **sample_info,
                    "state": state,
                    "images": images,
                    "action": self.robot.last_action.copy() if self.robot.moving else None,
                }
                self.records[frame_id] = record
                if self.first_record is None:
                    self.first_record = record
                self.action_samples.append((frame_id, record["action"]))
                while len(self.records) > 32:
                    self.records.popitem(last=False)
                self.condition.notify_all()
            frame_id += 1
            deadline = tick_started + step_seconds

    def control_actions(self) -> None:
        step_seconds = 1.0 / self.control_hz
        while not self.stop.is_set():
            with self.condition:
                self.condition.wait_for(lambda: self.actions or self.stop.is_set())
                if self.stop.is_set():
                    return
                queued = list(self.actions.items())
            deadline = time.monotonic()
            for tick, (action_index, action) in queued:
                if self.stop.wait(max(0.0, deadline - time.monotonic())):
                    return
                started = time.monotonic()
                self.chunk_lateness_ms.append(1000.0 * (started - deadline))
                self.chunk_action_ticks.append(tick)
                self.chunk_consume_times.append(started)
                if action_index != self.chunk_consumed:
                    raise RuntimeError(f"Out-of-order action: index={action_index}")
                self.robot.send(action)
                self.chunk_send_times.append(started)
                self.executed += 1
                with self.condition:
                    self.actions.pop(tick)
                    self.control_tick = tick
                    self.chunk_consumed += 1
                deadline = started + step_seconds
            if self.stop.wait(max(0.0, deadline - time.monotonic())):
                return
            completed_at = time.monotonic()
            with self.condition:
                self.completed_chunk = self.chunk_serial
                self.completed_chunk_info = {
                    "start_tick": self.chunk_start_tick,
                    "end_tick": self.chunk_end_tick,
                    "consumed": self.chunk_consumed,
                    "control_hz": self.control_hz,
                    "duration_ms": 1000.0 * (completed_at - self.chunk_consume_times[0]),
                    "completed_at": completed_at,
                    "first_action_at": self.chunk_consume_times[0],
                    "last_action_at": self.chunk_consume_times[-1],
                    "max_lateness_ms": max(self.chunk_lateness_ms),
                    "action_ticks": self.chunk_action_ticks.copy(),
                    "consume_intervals_ms": [
                        1000.0 * (right - left)
                        for left, right in zip(self.chunk_consume_times, self.chunk_consume_times[1:])
                    ],
                    "send_intervals_ms": [
                        1000.0 * (right - left)
                        for left, right in zip(self.chunk_send_times, self.chunk_send_times[1:])
                    ],
                }
                self.chunk_end_tick = None
                self.chunk_start_tick = None
                self.condition.notify_all()

    def stream_memory(self, session: str) -> None:
        url = self.cfg["server_url"].rstrip("/") + "/motion"
        packer = msgpack_numpy.Packer()
        with connect(
            url,
            compression=None,
            max_size=16 * 1024 * 1024,
            open_timeout=5.0,
            ping_timeout=15.0,
        ) as sock:
            with self._motion_lock:
                self._motion_ws = sock
            last = -1
            try:
                while not self.stop.is_set():
                    with self.condition:
                        self.condition.wait_for(lambda: self.tick > last or self.stop.is_set(), timeout=0.1)
                        if self.stop.is_set():
                            return
                        if self.tick <= last:
                            continue
                        record = self.first_record if last < 0 else self.records[self.tick]
                    sock.send(
                        packer.pack(
                            {
                                "session": session,
                                "frame_id": record["frame_id"],
                                "stamp": record["camera_receive_ns"]["head"] / 1e9,
                                "head": self.robot.encode_motion_image(record["images"]["head"]),
                            }
                        )
                    )
                    last = record["frame_id"]
            except ConnectionClosed:
                if not self.stop.is_set():
                    raise
            finally:
                with self._motion_lock:
                    if self._motion_ws is sock:
                        self._motion_ws = None

    def observation(self) -> tuple[dict[str, Any], float, dict[str, Any]]:
        with self.condition:
            def ready() -> bool:
                if self.tick < 0:
                    return False
                record = self.records[self.tick]
                return (
                    record["state_source_monotonic_s"] > self.observation_after
                    and min(record["camera_receive_ns"].values()) / 1e9 > self.observation_after
                )

            self.condition.wait_for(lambda: ready() or self.stop.is_set())
            if self.stop.is_set():
                raise RuntimeError("Capture stopped")
            frame_id = self.tick
            record = self.records[frame_id]
            indices = [max(0, frame_id + offset) for offset in (-20, -10, 0)]
            if any(idx not in self.records for idx in indices):
                raise RuntimeError(f"Camera history incomplete for frame {frame_id}: {indices}")
            history = [
                action
                for index, action in self.action_samples
                if frame_id - 300 <= index < frame_id and action is not None
            ]
            summary, pad = action_summary(history)
            history_images = [self.records[idx]["images"] for idx in indices]
            request: dict[str, Any] = {
                "frame_id": frame_id,
                "state": record["state"].copy(),
                "prompt": self.cfg["prompt"],
                "action_history": summary,
                "action_history_is_pad": pad,
                "observation_stamp": record["stamp"],
                "camera_sequences": record["camera_sequences"],
                "camera_receive_ns": record["camera_receive_ns"],
                "state_source_monotonic_s": record["state_source_monotonic_s"],
                "history_frame_ids": indices,
            }
        encode_started = time.monotonic()
        encoded = [self.robot.encode_images(images) for images in history_images]
        request["images"] = {role: [images[role] for images in encoded] for role in ("head", "left_wrist")}
        request["client_image_encode_ms"] = 1000.0 * (time.monotonic() - encode_started)
        return request, record["stamp"], record

    def schedule(self, actions: np.ndarray) -> int:
        with self.condition:
            if self.actions or self.chunk_end_tick is not None:
                raise RuntimeError("Cannot replace an action chunk while it is queued or executing")
            if len(actions) != 16:
                raise ValueError("A complete 16-action chunk is required")
            start_tick = self.control_tick + 1
            self.chunk_serial += 1
            self.chunk_start_tick = start_tick
            self.chunk_end_tick = start_tick + len(actions)
            self.chunk_lateness_ms = []
            self.chunk_action_ticks = []
            self.chunk_consume_times = []
            self.chunk_send_times = []
            self.chunk_consumed = 0
            self.scheduled += len(actions)
            self.actions = {start_tick + i: (i, row) for i, row in enumerate(actions)}
            self.condition.notify_all()
            return self.chunk_serial
