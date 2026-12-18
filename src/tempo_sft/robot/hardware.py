from __future__ import annotations

from contextlib import ExitStack
import logging
import math
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from .drivers import PiperArm, UvcCamera
from .runtime import FPS, encode_policy_frame

RAD_TO_DEG = 180.0 / math.pi
logger = logging.getLogger("tempo_sft.robot.hw")


def rad_m_to_deg_mm(state_rad_m: np.ndarray) -> np.ndarray:
    arr = np.asarray(state_rad_m, dtype=np.float64).reshape(7)
    out = np.empty(7, dtype=np.float32)
    out[:6] = arr[:6] * RAD_TO_DEG
    out[6] = arr[6] * 1000.0
    return out


def compute_cosine_duration(
    cur_rad_m: np.ndarray,
    goal_rad_m: np.ndarray,
    *,
    max_deg_s: float = 25.0,
    max_grip_m_s: float = 0.04,
    min_dur_s: float = 0.25,
) -> float:
    delta = np.asarray(goal_rad_m, dtype=np.float64).reshape(7) - np.asarray(cur_rad_m, dtype=np.float64).reshape(7)
    max_j_deg = float(np.max(np.abs(delta[:6])) * RAD_TO_DEG)
    max_g_m = float(abs(delta[6]))
    half_pi = math.pi / 2.0
    t_joint = (half_pi * max_j_deg) / max(float(max_deg_s), 1.0)
    t_grip = (half_pi * max_g_m) / max(float(max_grip_m_s), 0.005)
    return max(t_joint, t_grip, float(min_dur_s))


class TempoRobotHardware:
    execute = True

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        arm_cls: Any = None,
        camera_cls: Any = None,
        init_timeout_s: float = 5.0,
    ) -> None:
        cv2.setNumThreads(int(cfg.get("opencv_threads", 1)))
        arm_cls = arm_cls or PiperArm
        camera_cls = camera_cls or UvcCamera

        self.cfg = cfg
        self.enabled = False
        self.moving = False
        self.policy_send_allowed = False
        self.can_lock = threading.Lock()
        self.resources = ExitStack()

        self.arm = arm_cls(cfg["can_interface"], cfg)
        self.resources.callback(self.arm.close)
        try:
            self.cameras: dict[str, Any] = {}
            for role, node in cfg["cameras"].items():
                camera = camera_cls(role, node, cfg)
                self.cameras[role] = camera
                self.resources.callback(camera.close)
            deadline = time.monotonic() + float(init_timeout_s)
            for role, camera in self.cameras.items():
                with camera.condition:
                    camera.condition.wait_for(
                        lambda c=camera: bool(c.frames or c.error is not None),
                        timeout=max(0.0, deadline - time.monotonic()),
                    )
                    if camera.error is not None:
                        raise RuntimeError(f"Camera {role} failed: {cfg['cameras'][role]}") from camera.error
                    if not camera.frames:
                        raise TimeoutError(
                            f"Camera {role} produced no frames within {init_timeout_s}s: {cfg['cameras'][role]}"
                        )
                logger.info("Camera ready: %s -> %s", role, cfg["cameras"][role])

            wait_for = getattr(self.arm, "wait_for", None)
            if callable(wait_for) and hasattr(self.arm, "sdk"):
                wait_for(
                    lambda: self.arm.sdk.GetArmJointMsgs().time_stamp > 0
                    and self.arm.sdk.GetArmGripperMsgs_V3().time_stamp > 0,
                    "Robot feedback",
                )
            with self.can_lock:
                self.initial_pose = self.arm.read().values.astype(np.float32)
            self.last_action = self.initial_pose.copy()
        except BaseException:
            logger.exception("Device initialization failed")
            self.resources.close()
            raise

    def enable(self) -> None:
        with self.can_lock:
            self.arm.configure_student()
            actual = self.arm.prepare_student()
            self.enabled = True
            self.moving = False
            self.policy_send_allowed = False
            self.last_action = np.asarray(actual, dtype=np.float32).copy()
        logger.info("Follower arm enabled at %s", self.cfg["can_interface"])

    def begin_episode(self) -> None:
        with self.can_lock:
            cur = self.arm.read().values.astype(np.float32)
            self.last_action = cur.copy()
            self.moving = False
            self.policy_send_allowed = True

    def revoke_policy_send(self) -> None:
        with self.can_lock:
            self.policy_send_allowed = False
            self.moving = False

    def read_state_sample(self) -> Any:
        with self.can_lock:
            return self.arm.read()

    def read_state_rad_m(self) -> np.ndarray:
        return self.read_state_sample().values.astype(np.float32)

    def read_state_deg_mm(self) -> np.ndarray:
        return rad_m_to_deg_mm(self.read_state_rad_m())

    def sample(self) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
        images = {role: camera.latest() for role, camera in self.cameras.items()}
        state = self.read_state_sample()
        sample_wall = time.time()
        sample_monotonic_ns = time.monotonic_ns()
        state_anchor = float(state.source_s.min())
        state_age = sample_wall - state_anchor
        state_skew = float(state.source_s.max() - state_anchor)
        anchor_monotonic_ns = sample_monotonic_ns - round((sample_wall - state_anchor) * 1e9)
        camera_ages = {
            role: (sample_monotonic_ns - frame.receive_ns) / 1e6 for role, frame in images.items()
        }
        camera_skew = (
            max(frame.receive_ns for frame in images.values())
            - min(frame.receive_ns for frame in images.values())
        ) / 1e6
        sample_info = {
            "state_source_s": state.source_s.tolist(),
            "state_age_ms": state_age * 1000.0,
            "state_skew_ms": state_skew * 1000.0,
            "camera_sequences": {role: frame.sequence for role, frame in images.items()},
            "camera_receive_ns": {role: frame.receive_ns for role, frame in images.items()},
            "camera_age_ms": camera_ages,
            "camera_skew_ms": camera_skew,
            "stamp": sample_monotonic_ns / 1e9,
            "state_source_monotonic_s": anchor_monotonic_ns / 1e9,
        }
        return state.values.astype(np.float32), images, sample_info

    def encode_motion_image(self, frame: Any) -> bytes:
        return frame.jpeg

    def encode_images(self, images: dict[str, Any]) -> dict[str, bytes]:
        max_side = int(self.cfg.get("policy_image_max_side", 224))
        quality = int(self.cfg.get("policy_jpeg_quality", self.cfg["camera"]["jpeg_quality"]))
        return {
            role: encode_policy_frame(frame.image, max_side, quality) if max_side else frame.jpeg
            for role, frame in images.items()
        }

    def send(self, action: np.ndarray) -> None:
        arr = np.asarray(action, dtype=np.float32).reshape(7)
        with self.can_lock:
            if not self.policy_send_allowed:
                return
            sent = self.arm.send_action(arr).astype(np.float32)
            self.last_action = sent
            self.moving = True

    def hold_position(self) -> None:
        with self.can_lock:
            self.policy_send_allowed = False
            self.moving = False
            if not self.enabled:
                return
            current = self.arm.read().values.astype(np.float32)
            self.last_action = self.arm.send_action(current).astype(np.float32)
        logger.info("Arm stopped and holding current pose")

    def smooth_move_to(
        self,
        target_rad_m: np.ndarray,
        *,
        stop_event: threading.Event | None = None,
        cancel_check: Callable[[], bool] | None = None,
        max_deg_s: float = 25.0,
        max_grip_m_s: float = 0.04,
        on_send: Callable[[np.ndarray], None] | None = None,
    ) -> bool:
        with self.can_lock:
            cur = self.arm.read().values.astype(np.float32)

        goal = np.asarray(target_rad_m, dtype=np.float32).reshape(7).copy()
        delta = goal - cur
        max_j_deg = float(np.max(np.abs(delta[:6])) * RAD_TO_DEG)
        max_g_mm = float(abs(delta[6]) * 1000.0)
        if max_j_deg < 0.3 and max_g_mm < 1.0:
            with self.can_lock:
                sent = self.arm.send_action(goal).astype(np.float32)
            if on_send is not None:
                on_send(sent)
            return True

        dur_s = compute_cosine_duration(cur, goal, max_deg_s=max_deg_s, max_grip_m_s=max_grip_m_s)
        steps = max(2, int(math.ceil(dur_s * FPS)))
        logger.info("Returning smoothly to initial pose (max_joint=%.1f deg, %.2fs)", max_j_deg, dur_s)

        step_s = 1.0 / float(FPS)
        next_deadline = time.monotonic() + step_s
        for idx in range(1, steps + 1):
            if (stop_event is not None and stop_event.is_set()) or (cancel_check is not None and cancel_check()):
                self.hold_position()
                return False
            alpha = 0.5 * (1.0 - math.cos(math.pi * idx / steps))
            interp = (cur + alpha * delta).astype(np.float32)
            with self.can_lock:
                sent = self.arm.send_action(interp).astype(np.float32)
            if on_send is not None:
                on_send(sent)
            now = time.monotonic()
            rem = next_deadline - now
            if rem > 0.0:
                time.sleep(rem)
                next_deadline += step_s
            else:
                next_deadline = now + step_s

        self.hold_position()
        return True

    def close(self) -> None:
        self.revoke_policy_send()
        try:
            if self.enabled:
                self.hold_position()
        except Exception as exc:
            logger.warning("Skipped hold_position on close: %s", exc)
        finally:
            self.enabled = False
            self.resources.close()
