from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import errno
from functools import cached_property
import logging
import math
import struct
import threading
import time
from typing import Any

import cv2
import numpy as np

FACTORS = np.array([180000.0 / math.pi] * 6 + [1e6], dtype=np.float64)
TEACHER_JOINT_IDS = (0x155, 0x156, 0x157)
logger = logging.getLogger("tempo_sft.robot.drivers")


@dataclass
class ArmSample:
    values: np.ndarray
    source_s: np.ndarray


class PiperArm:
    def __init__(self, channel: str, cfg: dict[str, Any]) -> None:
        from piper_sdk import C_PiperInterface_V3

        self.channel = channel
        self.cfg = cfg
        self.teacher_joints_pending: set[int] = set()
        self.sdk = C_PiperInterface_V3(can_name=channel, judge_flag=False)
        sdk_logger = self.sdk.logger.logger
        sdk_logger.handlers.clear()
        sdk_logger.setLevel(logging.WARNING)
        sdk_logger.propagate = True
        self.sdk.ConnectPort(piper_init=False)

    def configure_student(self) -> None:
        self.sdk.MasterSlaveConfig(0xFC, 0, 0, 0)

    def receive_only(self, identifiers: tuple[int, ...], pending: set[int] | None = None) -> None:
        sdk = self.sdk
        bus = sdk.GetCanBus()
        updates = {
            0x151: sdk._UpdateArmModeCtrl,
            **dict.fromkeys(TEACHER_JOINT_IDS, sdk._UpdateArmJointCtrl),
            0x159: sdk._UpdateArmGripperCtrl_V3,
            0x2A1: sdk._UpdateArmStatus,
            **dict.fromkeys((0x2A5, 0x2A6, 0x2A7), sdk._UpdateArmJointState),
            0x2A8: sdk._UpdateArmGripperState_V3,
        }

        def receive(frame) -> None:
            update = updates.get(frame.arbitration_id)
            if update is not None and sdk._parser.DecodeMessage(frame, sdk.rx_msg):
                sdk._fps_counter.increment("CanMonitor")
                update(sdk.rx_msg)
                if pending:
                    pending.discard(frame.arbitration_id)

        bus.callback_function = receive
        bus.recv_bus.set_filters(
            [{"can_id": ident, "can_mask": 0x7FF, "extended": False} for ident in identifiers]
        )

    def read(self, teacher: bool = False) -> ArmSample:
        sdk = self.sdk
        if teacher:
            if self.teacher_joints_pending:
                raise RuntimeError(f"{self.channel}: leader feedback not ready")
            joint_cache, gripper_cache = "_arm_joint_ctrl_msgs", "_arm_gripper_ctrl_msgs_v3"
            joint_field, gripper_field = "joint_ctrl", "gripper_ctrl"
        else:
            joint_cache, gripper_cache = "_arm_joint_msgs", "_arm_gripper_msgs_v3"
            joint_field, gripper_field = "joint_state", "gripper_state"

        with getattr(sdk, joint_cache + "_mtx"):
            joints = getattr(sdk, joint_cache)
            j = getattr(joints, joint_field)
            joint_stamp = joints.time_stamp
            raw = [j.joint_1, j.joint_2, j.joint_3, j.joint_4, j.joint_5, j.joint_6]
        with getattr(sdk, gripper_cache + "_mtx"):
            gripper = getattr(sdk, gripper_cache)
            g = getattr(gripper, gripper_field)
            gripper_stamp = gripper.time_stamp
            raw.append(g.grippers_val)
            angle_mode = bool(g.status_code & 4) if teacher else g.mode != 0

        stamps = np.array([joint_stamp, gripper_stamp], dtype=np.float64)
        if np.any(stamps <= 0):
            raise RuntimeError(f"{self.channel}: arm state feedback not ready")
        if angle_mode:
            raise RuntimeError(f"{self.channel}: gripper mode mismatch (expected width mode)")
        return ArmSample(np.asarray(raw, dtype=np.float64) / FACTORS, stamps)

    def send_action(self, action: np.ndarray) -> np.ndarray:
        raw = np.rint(np.asarray(action, dtype=np.float64) * FACTORS).astype(np.int64)
        self.sdk.JointCtrl(*(int(v) for v in raw[:6]))
        self.sdk.GripperCtrl(int(raw[6]), int(self.cfg["teleop"]["gripper_effort"]), 0x01, 0)
        return raw / FACTORS

    def prepare_student(self) -> np.ndarray:
        status = self.sdk.GetArmStatus().arm_status
        if status.arm_status == 1 and status.err_code == 0:
            reset_sent = time.time()
            self.sdk.MotionCtrl_1(0x02, 0, 0)

            def reset_complete() -> bool:
                msg = self.sdk.GetArmStatus()
                return (
                    msg.time_stamp > reset_sent
                    and msg.arm_status.arm_status == 0
                    and msg.arm_status.err_code == 0
                )

            self.wait_for(reset_complete, "E-stop reset", stable_s=0.3)

        enable_sent = time.time()

        def motors_ready() -> bool:
            self.sdk.EnableArm()
            msg = self.sdk.GetArmStatus()
            st = msg.arm_status
            return (
                msg.time_stamp > enable_sent
                and st.arm_status == 0
                and st.err_code == 0
                and all(self.sdk.GetArmEnableStatus())
            )

        self.wait_for(motors_ready, "Motor enable", stable_s=0.3)
        current = self.read().values
        self.send_action(current)
        mode = 0xAD if self.cfg["teleop"]["control_mode"] == "move_js" else 0x00
        self.sdk.MotionCtrl_2(ctrl_mode=0x01, move_mode=0x01, is_mit_mode=mode)
        action = self.send_action(current)
        self.receive_only((0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8))
        return action

    def wait_for(self, ready, operation: str, stable_s: float = 0.0) -> None:
        deadline = time.monotonic() + 5.0
        stable_since = None
        while True:
            complete = ready()
            now = time.monotonic()
            if complete:
                if stable_since is None:
                    stable_since = now
                if now - stable_since >= stable_s:
                    return
            else:
                stable_since = None
            if now >= deadline:
                raise RuntimeError(f"{self.channel}: timed out waiting for {operation}")
            time.sleep(0.1)

    def close(self) -> None:
        self.sdk.DisconnectPort()


@dataclass
class CameraFrame:
    image: np.ndarray
    receive_ns: int
    sequence: int
    jpeg_quality: int = 85

    @cached_property
    def jpeg(self) -> bytes:
        ok, data = cv2.imencode(".jpg", self.image, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)])
        if not ok:
            raise RuntimeError("Camera JPEG encoding failed")
        return data.tobytes()


class UvcCamera:
    def __init__(self, role: str, node: str, cfg: dict[str, Any]) -> None:
        self.role = role
        self.cfg = cfg
        self.cap = cv2.VideoCapture(node, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"Failed to open camera {role} at {node}")

        opts = cfg["camera"]
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*opts["fourcc"]))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, opts["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, opts["height"])
        self.cap.set(cv2.CAP_PROP_FPS, opts["fps"])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, opts.get("buffers", 4))

        try:
            import fcntl

            with open(node, "rb", buffering=0) as fd:
                fcntl.ioctl(
                    fd,
                    0xC008561C,
                    struct.pack("Ii", 0x009A0903, int(opts.get("exposure_auto_priority", 0))),
                )
        except ImportError:
            pass
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTTY):
                self.cap.release()
                raise

        self.negotiated = {
            "width": round(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": round(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self.cap.get(cv2.CAP_PROP_FPS),
            "fourcc": int(self.cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii", errors="replace"),
            "buffers": round(self.cap.get(cv2.CAP_PROP_BUFFERSIZE)),
        }
        if any(self.negotiated[k] != opts[k] for k in ("width", "height", "fourcc")):
            self.cap.release()
            raise RuntimeError(f"Camera {role} rejected format {opts}: got {self.negotiated}")

        self.stop = threading.Event()
        self.frames: deque[CameraFrame] = deque(maxlen=32)
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self.run, name=f"cam-{role}", daemon=True)
        self.thread.start()

    def run(self) -> None:
        try:
            sequence = 0
            while not self.stop.is_set():
                ok, image = self.cap.read()
                stamp = time.monotonic_ns()
                if not ok:
                    raise RuntimeError(f"Camera {self.role} read failed")
                with self.condition:
                    self.frames.append(CameraFrame(image, stamp, sequence, self.cfg["camera"]["jpeg_quality"]))
                    self.condition.notify_all()
                sequence += 1
        except Exception as exc:
            self.error = exc

    def latest(self) -> CameraFrame:
        if self.error is not None:
            raise RuntimeError(str(self.error))
        with self.lock:
            if not self.frames:
                raise RuntimeError(f"Camera {self.role} has not produced frames yet")
            return self.frames[-1]

    def close(self) -> None:
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=2.0)
        if self.thread.is_alive():
            logger.warning("Camera %s reader thread did not stop cleanly before release", self.role)
        self.cap.release()
