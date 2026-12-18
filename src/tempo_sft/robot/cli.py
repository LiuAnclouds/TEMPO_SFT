from __future__ import annotations

import argparse
from datetime import datetime
import logging
from pathlib import Path
import signal
import sys
from typing import Any

import cv2

from tempo_sft.config import find_repo_root, load_robot_config
from tempo_sft.logger import RingLogHandler, setup_logger
from .controller import TempoConsoleController, probe_server_metadata
from .hardware import TempoRobotHardware
from .recorder import VideoExportWorker
from .web_ui import TempoWebBridge, TempoWebServer, local_address

logger = logging.getLogger("tempo_sft.robot.cli")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive TEMPO 4-task edge console with Web UI, hotkeys, and synced dual-view MP4 recording."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to robot.yaml")
    parser.add_argument("--server-url", default=None, help="TEMPO WebSocket server URL (e.g. ws://127.0.0.1:8001)")
    parser.add_argument("--can-interface", default=None, help="Follower arm SocketCAN interface name")
    parser.add_argument("--control-hz", type=float, choices=(30, 50, 60), default=None, help="Control loop rate (Hz)")
    parser.add_argument("--web-host", default=None, help="Web console bind host")
    parser.add_argument("--web-port", type=int, default=None, help="Web console HTTP port")
    parser.add_argument("--no-web", action="store_true", default=None, help="Disable built-in Web console")
    parser.add_argument("--record-dir", type=Path, default=None, help="Override recording session output directory")
    parser.add_argument("--no-auto-record", action="store_true", default=None, help="Disable auto video recording")
    parser.add_argument("--export-crf", type=int, default=None, help="H.264 CRF quality for exported MP4s")
    parser.add_argument("--export-threads", type=int, default=None, help="Worker threads for idle MP4 encoding")
    parser.add_argument("--no-probe-server", action="store_true", help="Skip startup server metadata check")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    return parser


def run_console(args: argparse.Namespace) -> None:
    repo_root = find_repo_root()
    default_cfg = repo_root / "configs" / "robot.yaml"
    cfg_path = args.config if args.config is not None else (default_cfg if default_cfg.is_file() else None)

    robot_cfg = load_robot_config(
        cfg_path,
        {
            "server_url": args.server_url,
            "can_interface": args.can_interface,
            "control_hz": args.control_hz,
            "web_host": args.web_host,
            "web_port": args.web_port,
            "web_enabled": False if args.no_web else None,
            "record_dir": str(args.record_dir) if args.record_dir is not None else None,
            "auto_record": False if args.no_auto_record else None,
            "export_crf": args.export_crf,
            "export_threads": args.export_threads,
            "logging_level": "DEBUG" if args.debug else None,
        },
    )

    ring_logs = RingLogHandler(maxlen=200)
    setup_logger("tempo_sft.robot", robot_cfg.logging_level, extra_handlers=[ring_logs], attach_root=True)
    cv2.setNumThreads(int(robot_cfg.opencv_threads))

    session_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path(robot_cfg.recording.output_dir) / f"session_{session_stamp}"
    session_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = session_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    runtime_cfg = robot_cfg.to_runtime_dict()
    hw = TempoRobotHardware(runtime_cfg)
    web_bridge: TempoWebBridge | None = None
    web_server: TempoWebServer | None = None
    exporter: VideoExportWorker | None = None
    controller: TempoConsoleController | None = None

    try:
        if robot_cfg.web.enabled:
            web_bridge = TempoWebBridge(
                hw=hw,
                cfg=runtime_cfg,
                videos_dir=videos_dir,
                log_handler=ring_logs,
            )
            web_server = TempoWebServer(web_bridge, host=robot_cfg.web.host, port=robot_cfg.web.port)
            web_server.start()
            logger.info("Web UI ready: http://%s:%d", local_address(robot_cfg.web.host), web_server.port)

        if not args.no_probe_server:
            meta = probe_server_metadata(robot_cfg.server_url, timeout_s=5.0)
            if meta.get("action_shape") != [16, 7] or meta.get("fps") != 30:
                raise RuntimeError(f"Server action contract differs from client: {meta}")
            if web_bridge is not None:
                web_bridge.set_server_meta(meta)
            logger.info(
                "TEMPO server reachable: url=%s ckpt=%s",
                robot_cfg.server_url,
                meta.get("checkpoint"),
            )

        # 启动即直接使能并进入可控制状态，不设只读演练模式。
        hw.enable()

        def is_idle() -> bool:
            return controller is None or controller.is_idle()

        exporter = VideoExportWorker(
            session_dir=session_dir,
            is_idle_fn=is_idle,
            fps=30,
            crf=robot_cfg.recording.crf,
            threads=robot_cfg.recording.threads,
            on_update=(lambda: controller._sync_web()) if controller else None,
        )

        controller = TempoConsoleController(
            hw=hw,
            cfg=runtime_cfg,
            exporter=exporter,
            session_dir=session_dir,
            web_bridge=web_bridge,
            auto_record=robot_cfg.recording.auto_record,
        )
        exporter.on_update = lambda: controller._sync_web()

        def on_signal(signum: int, _frame: Any) -> None:
            logger.warning("Signal %d received; stopping arm and flushing session", signum)
            if controller is not None:
                controller.request_quit()

        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)

        controller.run()
    finally:
        hw.close()
        if exporter is not None:
            stats = exporter.stats()
            if stats["export_pending"] > 0:
                logger.info("Hardware released; finishing %d pending MP4 export(s)", stats["export_pending"])
            exporter.close(wait_pending=True, timeout_s=120.0)
        if web_server is not None:
            web_server.close()


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_console(args)


if __name__ == "__main__":
    main()
