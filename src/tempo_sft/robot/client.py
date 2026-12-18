from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from websockets.sync.client import connect

from openpi_client import msgpack_numpy
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from tempo_sft.config import find_repo_root, load_robot_config
from tempo_sft.logger import setup_logger
from .runtime import encode_policy_frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthetic two-machine WebSocket smoke test over /motion and /infer without cameras or CAN."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to robot.yaml")
    parser.add_argument("--server-url", default=None, help="TEMPO WebSocket server URL")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    default_cfg = find_repo_root() / "configs" / "robot.yaml"
    cfg_path = args.config if args.config is not None else (default_cfg if default_cfg.is_file() else None)
    cfg = load_robot_config(
        cfg_path,
        {
            "server_url": args.server_url,
            "logging_level": "DEBUG" if args.debug else None,
        },
    )
    log = setup_logger("tempo_sft.e2e", cfg.logging_level)

    cam_q = int(cfg.camera.jpeg_quality)
    pol_side = int(cfg.policy_image_max_side)
    pol_q = int(cfg.policy_jpeg_quality)

    policy = WebsocketClientPolicy(host=cfg.server_url)
    try:
        meta = policy.get_server_metadata()
        log.info("Connected to server: config=%s action_shape=%s fps=%s", meta.get("config"), meta.get("action_shape"), meta.get("fps"))
        assert meta.get("config") == "pi05_piper_tempo", f"Unexpected config: {meta}"
        assert meta.get("action_shape") == [16, 7], f"Unexpected action_shape: {meta}"
        assert meta.get("fps") == 30, f"Unexpected fps: {meta}"
        session = meta["session"]

        rng = np.random.default_rng(42)
        base_head = rng.integers(40, 200, size=(480, 640, 3), dtype=np.uint8)
        base_wrist = rng.integers(40, 200, size=(480, 640, 3), dtype=np.uint8)
        head_pol_jpgs: list[bytes] = []

        motion_url = cfg.server_url.rstrip("/") + "/motion"
        packer = msgpack_numpy.Packer()
        t0 = time.monotonic()
        with connect(motion_url, compression=None, max_size=16 * 1024 * 1024, open_timeout=20, ping_timeout=20) as mws:
            for fid in range(25):
                frame = np.roll(base_head, shift=fid * 3, axis=1)
                head_pol_jpgs.append(encode_policy_frame(frame, pol_side, pol_q))
                ok, cam_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), cam_q])
                if not ok:
                    raise RuntimeError("Failed to encode synthetic camera JPEG")
                stamp = t0 + fid / 30.0
                mws.send(packer.pack({"session": session, "frame_id": fid, "stamp": stamp, "head": cam_buf.tobytes()}))
                time.sleep(0.033)

            wrist_pol_jpg = encode_policy_frame(base_wrist, pol_side, pol_q)
            for idx, task_id in enumerate(sorted(cfg.tasks.keys(), key=int)):
                fid = 24 + idx
                if idx > 0:
                    frame = np.roll(base_head, shift=fid * 3, axis=1)
                    head_pol_jpgs.append(encode_policy_frame(frame, pol_side, pol_q))
                    ok, cam_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), cam_q])
                    if not ok:
                        raise RuntimeError("Failed to encode synthetic camera JPEG")
                    mws.send(packer.pack({"session": session, "frame_id": fid, "stamp": t0 + fid / 30.0, "head": cam_buf.tobytes()}))
                    time.sleep(0.033)

                stamp = time.monotonic()
                cam_ns = int(stamp * 1e9)
                req = {
                    "session": session,
                    "frame_id": fid,
                    "state": np.zeros(7, dtype=np.float32),
                    "prompt": cfg.tasks[task_id],
                    "action_history": np.zeros((10, 7), dtype=np.float32),
                    "action_history_is_pad": np.ones(10, dtype=bool),
                    "observation_stamp": stamp,
                    "camera_sequences": {"head": fid, "left_wrist": fid},
                    "camera_receive_ns": {"head": cam_ns, "left_wrist": cam_ns},
                    "images": {
                        "head": [head_pol_jpgs[max(0, fid - 20)], head_pol_jpgs[max(0, fid - 10)], head_pol_jpgs[fid]],
                        "left_wrist": [wrist_pol_jpg, wrist_pol_jpg, wrist_pol_jpg],
                    },
                }
                req_t0 = time.monotonic()
                res = policy.infer(req)
                rt_ms = (time.monotonic() - req_t0) * 1000.0
                actions = np.asarray(res["actions"], dtype=np.float32)
                assert actions.shape == (16, 7), f"Bad actions shape: {actions.shape}"
                assert np.isfinite(actions).all(), "Non-finite actions returned"
                assert res.get("sam_frame_id", -1) >= 0, f"SAM2 did not advance: {res}"
                summary = {
                    "task_id": task_id,
                    "frame_id": fid,
                    "sam_frame_id": res["sam_frame_id"],
                    "roundtrip_ms": round(rt_ms, 2),
                    "policy_ms": round(res["server_timing"]["policy_ms"], 2),
                    "infer_ms": round(res["policy_timing"]["infer_ms"], 2),
                }
                log.info("E2E infer ok | %s", json.dumps(summary, ensure_ascii=False))

        log.info("All 4 TEMPO SFT tasks verified end-to-end over WebSocket")
    finally:
        policy._ws.close()


if __name__ == "__main__":
    main()
