from collections import deque
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

HAS_ROBOT_DEPS = all(
    importlib.util.find_spec(mod) is not None for mod in ("cv2", "flask", "werkzeug", "websockets")
)
HAS_AV = importlib.util.find_spec("av") is not None


@dataclass
class MockFrame:
    sequence: int
    receive_ns: int
    image: np.ndarray
    jpeg: bytes


@dataclass
class MockArmState:
    values: np.ndarray
    source_s: np.ndarray


class MockCamera:
    def __init__(self, role: str, _node: str, _cfg: dict) -> None:
        import cv2

        self.role = role
        self.condition = threading.Condition()
        self.frames: deque[MockFrame] = deque(maxlen=60)
        self.error = None
        self.stop = threading.Event()
        self._seq = 0
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:, :, 1] = 160 if role == "head" else 90
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        assert ok
        self._jpeg = enc.tobytes()
        self._img = img
        self._push()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _push(self) -> None:
        self._seq += 1
        frame = MockFrame(
            sequence=self._seq,
            receive_ns=time.monotonic_ns(),
            image=self._img,
            jpeg=self._jpeg,
        )
        with self.condition:
            self.frames.append(frame)
            self.condition.notify_all()

    def _loop(self) -> None:
        while not self.stop.is_set():
            time.sleep(0.025)
            self._push()

    def latest(self) -> MockFrame:
        with self.condition:
            return self.frames[-1]

    def close(self) -> None:
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        self._thread.join(timeout=1.0)


class MockArm:
    def __init__(self, _can_if: str, _cfg: dict) -> None:
        self.pose = np.array([0.0, 0.1, -0.2, 0.0, 0.3, 0.0, 0.04], dtype=np.float32)
        self.configured = False
        self.sent_actions: list[np.ndarray] = []
        self.closed = False

    def configure_student(self) -> None:
        self.configured = True

    def prepare_student(self) -> np.ndarray:
        return self.pose.copy()

    def read(self) -> MockArmState:
        now = time.time()
        return MockArmState(values=self.pose.copy(), source_s=np.full(7, now, dtype=np.float64))

    def send_action(self, action: np.ndarray) -> np.ndarray:
        arr = np.asarray(action, dtype=np.float32).reshape(7)
        self.sent_actions.append(arr.copy())
        self.pose = arr.copy()
        return self.pose.copy()

    def close(self) -> None:
        self.closed = True


class MockPolicyClient:
    def __init__(self, _url: str) -> None:
        self.session = "mock-session"
        self.calls = 0

    def get_server_metadata(self) -> dict:
        return {
            "session": self.session,
            "config": "pi05_piper_tempo",
            "checkpoint": "checkpoints/epoch5",
            "action_shape": [16, 7],
            "fps": 30,
            "sampling_steps": 10,
        }

    def infer(self, obs: dict) -> dict:
        self.calls += 1
        time.sleep(0.03)
        base = np.asarray(obs["state"], dtype=np.float32).reshape(1, 7)
        chunk = np.repeat(base, 16, axis=0)
        return {
            "session": obs["session"],
            "frame_id": obs["frame_id"],
            "observation_stamp": obs["observation_stamp"],
            "camera_sequences": obs["camera_sequences"],
            "sam_frame_id": obs["frame_id"],
            "sam_stamp": obs["camera_receive_ns"]["head"] / 1e9,
            "actions": chunk,
            "policy_timing": {"infer_ms": 22.0},
            "server_timing": {"decode_images_ms": 1.5, "policy_ms": 22.0, "receive_to_result_ms": 25.0},
        }

    def close(self) -> None:
        pass


@unittest.skipUnless(HAS_ROBOT_DEPS, "robot dependencies not installed")
class TestRobotConsole(unittest.TestCase):
    def _build_hw(self):
        from tempo_sft.config import RobotConfig
        from tempo_sft.robot.hardware import TempoRobotHardware

        cfg = RobotConfig(server_url="ws://127.0.0.1:9999").to_runtime_dict()
        hw = TempoRobotHardware(cfg, arm_cls=MockArm, camera_cls=MockCamera, init_timeout_s=2.0)
        return cfg, hw

    def test_cli_direct_execute_and_no_dry_run_flags(self) -> None:
        from tempo_sft.robot.cli import build_parser

        parser = build_parser()
        option_strings = {opt for action in parser._actions for opt in action.option_strings}
        self.assertNotIn("--execute", option_strings)
        self.assertNotIn("--dry-run", option_strings)

        _, hw = self._build_hw()
        try:
            self.assertTrue(hw.execute)
            hw.enable()
            self.assertTrue(hw.enabled)
            self.assertTrue(hw.arm.configured)
        finally:
            hw.close()

    def test_web_ui_endpoints_and_security(self) -> None:
        from tempo_sft.robot.web_ui import TempoWebBridge, create_web_app

        cfg, hw = self._build_hw()
        try:
            hw.enable()
            with tempfile.TemporaryDirectory() as tmp:
                bridge = TempoWebBridge(hw=hw, cfg=cfg, videos_dir=Path(tmp))
                bridge.update(episode_id="ep_live_01", phase="running")
                app = create_web_app(bridge)
                client = app.test_client()

                self.assertEqual(client.get("/").status_code, 200)
                state = client.get("/api/state").get_json()
                self.assertEqual(state["state"]["phase"], "running")
                self.assertEqual(len(state["tasks"]), 4)

                ok_res = client.post("/api/key", json={"key": "c", "episode_id": "ep_live_01"})
                self.assertEqual(ok_res.status_code, 200)

                stale_res = client.post("/api/key", json={"key": "f", "episode_id": "ep_old"})
                self.assertEqual(stale_res.status_code, 409)

                bad_res = client.post("/api/key", json={"key": "invalid"})
                self.assertEqual(bad_res.status_code, 400)

                trav = client.get("/api/videos/..%2Fsecret.mp4")
                self.assertEqual(trav.status_code, 404)
        finally:
            hw.close()

    def test_episode_run_and_success_save_without_exporter(self) -> None:
        from websockets.sync.server import serve
        from tempo_sft.robot.controller import TempoConsoleController
        from tempo_sft.robot.web_ui import TempoWebBridge

        motion_frames: list[bytes] = []

        def handle_motion(ws) -> None:
            for msg in ws:
                if isinstance(msg, bytes):
                    motion_frames.append(msg)

        ws_srv = serve(handle_motion, "127.0.0.1", 0)
        ws_port = int(ws_srv.socket.getsockname()[1])
        ws_thread = threading.Thread(target=ws_srv.serve_forever, daemon=True)
        ws_thread.start()

        cfg, hw = self._build_hw()
        cfg["server_url"] = f"ws://127.0.0.1:{ws_port}"
        try:
            hw.enable()
            with tempfile.TemporaryDirectory() as tmp:
                session_dir = Path(tmp) / "session"
                videos_dir = session_dir / "videos"
                videos_dir.mkdir(parents=True, exist_ok=True)
                bridge = TempoWebBridge(hw=hw, cfg=cfg, videos_dir=videos_dir)
                ctrl = TempoConsoleController(
                    hw=hw,
                    cfg=cfg,
                    exporter=None,
                    session_dir=session_dir,
                    web_bridge=bridge,
                    policy_client_cls=MockPolicyClient,
                    auto_record=True,
                )

                # 启动 Task 0 -> 收到 chunk 后按 c 标记成功 -> q 退出
                t = threading.Thread(target=ctrl.run, daemon=True)
                t.start()
                bridge.push_key("1")

                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    if bridge.snapshot()["state"]["executed_actions"] >= 16:
                        break
                    time.sleep(0.05)

                ep_id = bridge.current_episode_id()
                self.assertTrue(ep_id.startswith("task0_ep01_"))
                bridge.push_key("c", episode_id=ep_id)

                while time.monotonic() < deadline:
                    if ctrl.is_idle() and ctrl.total_success == 1:
                        break
                    time.sleep(0.05)

                bridge.push_key("q")
                t.join(timeout=3.0)

                self.assertEqual(ctrl.total_runs, 1)
                self.assertEqual(ctrl.total_success, 1)
                ep_dir = session_dir / "episodes" / ep_id
                meta = json.loads((ep_dir / "episode_meta.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["outcome"], "success")
                self.assertGreaterEqual(meta["executed_actions"], 16)
                self.assertGreater(len(motion_frames), 0)
                self.assertTrue((ep_dir / "front.mjpgbin").is_file())
                self.assertTrue((ep_dir / "wrist.mjpgbin").is_file())
                self.assertTrue((ep_dir / "chunks.jsonl").is_file())
        finally:
            hw.close()
            ws_srv.shutdown()
            ws_thread.join(timeout=2.0)

    @unittest.skipUnless(HAS_AV, "PyAV (av) not installed")
    def test_video_export_worker_produces_synced_h264_mp4s(self) -> None:
        import av
        import cv2
        from tempo_sft.robot.recorder import VideoExportWorker

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "session"
            ep_dir = session_dir / "episodes" / "ep01"
            ep_dir.mkdir(parents=True, exist_ok=True)
            hdr = struct.Struct("<QQI")

            front_img = np.full((480, 640, 3), 80, dtype=np.uint8)
            wrist_img = np.full((480, 640, 3), 160, dtype=np.uint8)
            _, f_jpg = cv2.imencode(".jpg", front_img)
            _, w_jpg = cv2.imencode(".jpg", wrist_img)

            base_ns = 1_000_000_000
            with open(ep_dir / "front.mjpgbin", "wb") as ffp, open(ep_dir / "wrist.mjpgbin", "wb") as wfp:
                for idx in range(10):
                    ts = base_ns + idx * 33_333_333
                    ffp.write(hdr.pack(ts, ts, len(f_jpg)) + f_jpg.tobytes())
                    wfp.write(hdr.pack(ts + 5_000_000, ts + 5_000_000, len(w_jpg)) + w_jpg.tobytes())

            worker = VideoExportWorker(
                session_dir=session_dir,
                is_idle_fn=lambda: True,
                fps=30,
                crf=23,
                threads=1,
            )
            try:
                worker.enqueue(
                    {
                        "episode_id": "ep01",
                        "ep_counter": 1,
                        "task_id": 0,
                        "task_label": "Green Block -> Green Cup",
                        "outcome": "success",
                        "prefix": "ep01_task0_success",
                        "episode_dir": str(ep_dir),
                        "duration_s": 0.33,
                        "head_frames": 10,
                        "wrist_frames": 10,
                    }
                )
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    st = worker.stats()
                    if st["export_done"] == 1 or st["export_failed"] > 0:
                        break
                    time.sleep(0.1)

                st = worker.stats()
                self.assertEqual(st["export_done"], 1, msg=f"Export stats: {st}")
                self.assertEqual(st["export_failed"], 0)
                comb_mp4 = session_dir / "videos" / "ep01_task0_success_front_wrist.mp4"
                self.assertTrue(comb_mp4.is_file())
                with av.open(str(comb_mp4)) as c:
                    s = c.streams.video[0]
                    self.assertEqual((s.codec_context.width, s.codec_context.height), (1280, 480))
            finally:
                worker.close(wait_pending=True, timeout_s=10.0)


if __name__ == "__main__":
    unittest.main()
