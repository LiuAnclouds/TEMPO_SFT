from __future__ import annotations

from dataclasses import dataclass, field
import errno
from pathlib import Path
import queue
import socket
import threading
import time
from typing import Any

from tempo_sft.logger import RingLogHandler
from .controller import build_task_catalog
from .hardware import FPS, rad_m_to_deg_mm
from .keys import KeyCommand, VALID_KEYS, normalize_key_token


def local_address(host: str) -> str:
    if host not in ("0.0.0.0", "::", ""):
        return host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            return str(probe.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def find_available_port(host: str, candidates: list[int]) -> int:
    bind_host = "0.0.0.0" if host in ("0.0.0.0", "") else host
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    for idx, port in enumerate(candidates):
        if port == 0:
            return 0
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((bind_host, port))
                return port
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE or idx == len(candidates) - 1:
                    raise
    return 0


@dataclass
class TempoWebBridge:
    hw: Any
    cfg: dict[str, Any]
    videos_dir: Path
    server_meta: dict[str, Any] = field(default_factory=dict)
    key_queue: queue.Queue[KeyCommand] = field(default_factory=queue.Queue)
    log_handler: RingLogHandler = field(default_factory=RingLogHandler)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._ep_t0: float | None = None
        self._tasks = [
            {
                "task_id": t.task_id,
                "key": t.key,
                "short_label": t.short_label,
                "prompt": t.prompt,
            }
            for t in build_task_catalog(self.cfg)
        ]
        self._state: dict[str, Any] = {
            "phase": "idle",
            "phase_label": "Idle (ready)",
            "recording": False,
            "auto_record": True,
            "ep_counter": 0,
            "episode_id": "",
            "task_id": None,
            "task_label": "",
            "prompt": "",
            "chunk_id": 0,
            "executed_actions": 0,
            "ep_elapsed_s": 0.0,
            "last_rtt_ms": None,
            "last_policy_ms": None,
            "sam_frame_id": None,
            "sam_lag_ms": None,
            "outcome": None,
            "total_runs": 0,
            "total_success": 0,
            "total_fail": 0,
            "export_pending": 0,
            "export_done": 0,
            "export_failed": 0,
            "export_paused": False,
            "rec_frames": {"head": 0, "left_wrist": 0, "dropped": 0},
        }
        self._episodes: list[dict[str, Any]] = []

    def set_server_meta(self, meta: dict[str, Any]) -> None:
        with self._lock:
            self.server_meta = dict(meta)

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            if "ep_t0" in kwargs:
                self._ep_t0 = kwargs.pop("ep_t0")
            if "episodes" in kwargs:
                self._episodes = list(kwargs.pop("episodes"))
            self._state.update(kwargs)

    def push_key(self, key: str, episode_id: str | None = None) -> None:
        self.key_queue.put(KeyCommand(key=key, episode_id=episode_id, source="web"))

    def current_episode_id(self) -> str:
        with self._lock:
            return str(self._state.get("episode_id", ""))

    def current_phase(self) -> str:
        with self._lock:
            return str(self._state.get("phase", "idle"))

    def _read_robot_state(self) -> dict[str, Any]:
        init_deg = rad_m_to_deg_mm(self.hw.initial_pose)
        try:
            cur_deg = self.hw.read_state_deg_mm()
            delta_deg = cur_deg - init_deg
            return {
                "ready": True,
                "initial_deg_mm": [round(float(v), 2) for v in init_deg],
                "current_deg_mm": [round(float(v), 2) for v in cur_deg],
                "delta_deg_mm": [round(float(v), 2) for v in delta_deg],
            }
        except Exception:
            return {
                "ready": False,
                "initial_deg_mm": [round(float(v), 2) for v in init_deg],
                "current_deg_mm": [],
                "delta_deg_mm": [],
            }

    def _read_camera_stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        cameras = getattr(self.hw, "cameras", {}) or {}
        now_ns = time.monotonic_ns()
        for role, cam in cameras.items():
            seq = -1
            fps = 0.0
            age_ms = 0.0
            ready = False
            try:
                if hasattr(cam, "condition") and hasattr(cam, "frames"):
                    with cam.condition:
                        frames = cam.frames
                        if frames:
                            ready = True
                            seq = int(getattr(frames[-1], "sequence", 0))
                            age_ms = round(max(0.0, (now_ns - int(frames[-1].receive_ns)) / 1e6), 1)
                            if len(frames) >= 2:
                                dt_ns = int(frames[-1].receive_ns) - int(frames[0].receive_ns)
                                if dt_ns > 0:
                                    fps = round((len(frames) - 1) * 1e9 / float(dt_ns), 1)
                elif callable(getattr(cam, "latest", None)):
                    frame = cam.latest()
                    ready = frame is not None
                    seq = int(getattr(frame, "sequence", 0)) if ready else -1
            except Exception:
                pass
            out[role] = {"sequence": seq, "fps": fps, "age_ms": age_ms, "ready": ready}
        return out

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            state_copy = dict(self._state)
            ep_t0 = self._ep_t0
            episodes_copy = list(self._episodes)
            meta_copy = dict(self.server_meta)

        if state_copy["phase"] in ("starting", "running", "stopping") and ep_t0 is not None:
            state_copy["ep_elapsed_s"] = round(max(0.0, time.monotonic() - ep_t0), 1)

        ckpt = str(meta_copy.get("checkpoint") or "")
        ckpt_name = Path(ckpt).name if ckpt else "epoch5"
        server_info = {
            "url": self.cfg.get("server_url"),
            "config": meta_copy.get("config", "pi05_piper_tempo"),
            "checkpoint": ckpt_name,
            "sampling_steps": int(meta_copy.get("sampling_steps", 10)),
            "fps": int(meta_copy.get("fps", FPS)),
            "control_hz": int(self.cfg.get("control_hz", FPS)),
        }
        return {
            "state": state_copy,
            "tasks": self._tasks,
            "server": server_info,
            "cameras": self._read_camera_stats(),
            "robot": self._read_robot_state(),
            "episodes": episodes_copy,
            "logs": self.log_handler.recent(60),
            "ts": time.time(),
        }


def resolve_camera_role(role: str, cameras: dict[str, Any]) -> Any:
    aliases = {"front": "head", "wrist": "left_wrist"}
    key = role if role in cameras else aliases.get(role, role)
    return cameras.get(key)


def create_web_app(bridge: TempoWebBridge) -> Any:
    from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory

    web_root = Path(__file__).resolve().parent / "web"
    app = Flask(
        __name__,
        template_folder=str(web_root / "templates"),
        static_folder=str(web_root / "static"),
    )

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/state")
    def api_state():
        resp = jsonify(bridge.snapshot())
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.post("/api/key")
    def api_key():
        data = request.get_json(silent=True) or {}
        key = normalize_key_token(str(data.get("key", "")))
        if key is None or key not in VALID_KEYS:
            return jsonify({"ok": False, "error": f"Unsupported key: {data.get('key')!r}"}), 400

        req_ep_id = data.get("episode_id")
        if req_ep_id is not None:
            req_ep_id = str(req_ep_id).strip()
            active_ep_id = bridge.current_episode_id()
            if req_ep_id and active_ep_id and req_ep_id != active_ep_id:
                return jsonify({"ok": False, "error": "Episode already changed"}), 409

        bridge.push_key(key, episode_id=req_ep_id or None)
        return jsonify({"ok": True, "key": key})

    @app.get("/video/<role>")
    def video_stream(role: str):
        cameras = getattr(bridge.hw, "cameras", {}) or {}
        cam = resolve_camera_role(role, cameras)
        if cam is None:
            return ("Camera not found", 404)

        def generate():
            if hasattr(cam, "condition") and hasattr(cam, "frames") and hasattr(cam, "stop"):
                seq = -1
                while not cam.stop.is_set():
                    with cam.condition:
                        cam.condition.wait_for(
                            lambda: cam.stop.is_set()
                            or getattr(cam, "error", None) is not None
                            or (cam.frames and cam.frames[-1].sequence != seq),
                            timeout=1.0,
                        )
                        if cam.stop.is_set() or getattr(cam, "error", None) is not None or not cam.frames:
                            continue
                        frame = cam.frames[-1]
                    seq = frame.sequence
                    jpg = getattr(frame, "jpeg", None)
                    if jpg:
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode("ascii")
                            + b"\r\nX-Frame-Sequence: "
                            + str(seq).encode("ascii")
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
            else:
                while True:
                    frame = cam.latest()
                    jpg = getattr(frame, "jpeg", None)
                    if jpg:
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                    time.sleep(0.05)

        return Response(
            generate(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/videos/<filename>")
    def download_video(filename: str):
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.lower().endswith(".mp4"):
            abort(404)
        target = bridge.videos_dir / safe_name
        if not target.is_file():
            abort(404)
        return send_from_directory(str(bridge.videos_dir.resolve()), safe_name, mimetype="video/mp4")

    return app


class TempoWebServer:
    """Background HTTP server serving the live MJPEG dashboard and button controls."""

    def __init__(self, bridge: TempoWebBridge, *, host: str = "0.0.0.0", port: int = 8765) -> None:
        from werkzeug.serving import WSGIRequestHandler, make_server

        class QuietPollHandler(WSGIRequestHandler):
            def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
                if str(code).startswith(("2", "3")):
                    return
                super().log_request(code, size)

        app = create_web_app(bridge)
        candidates = [0] if port == 0 else [*range(port, port + 10), 0]
        chosen = find_available_port(host, candidates)
        self.server = make_server(host, chosen, app, threaded=True, request_handler=QuietPollHandler)
        self.port = int(self.server.server_port)
        self._thread = threading.Thread(target=self.server.serve_forever, name="tempo-web-ui", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
