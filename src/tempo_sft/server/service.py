from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import threading
import time
import traceback
import uuid

import cv2
import numpy as np
import torch
from websockets.asyncio.server import serve

from openpi.policies.policy_config import create_trained_policy
from openpi.training.config import get_config
from openpi_client import msgpack_numpy
from tempo_sft.config import ServerConfig
from tempo_sft.data.sam2_encoder import build_sam2_tiny
from tempo_sft.server.streaming_memory import SamPipeline, StreamingSamMemory

WARMUP_PROMPT = (
    "Pick up the green rectangular block from the slowly moving blue plate and place it in the green paper cup."
)
logger = logging.getLogger("tempo_sft.server")


def decode_jpeg(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid JPEG image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_image(data) -> np.ndarray:
    if isinstance(data, np.ndarray):
        image = np.asarray(data)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected RGB uint8 image, got {image.shape} {image.dtype}")
        return np.ascontiguousarray(image)
    return decode_jpeg(data)


class PiperService:
    def __init__(self, cfg: ServerConfig) -> None:
        self.cfg = cfg
        self.session: str | None = None
        self.policy_lock = threading.Lock()
        self.sam_lock = threading.Lock()
        self.policy_executor = ThreadPoolExecutor(max_workers=1)

        ckpt_path = Path(cfg.checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {ckpt_path}. Download weights or set model.checkpoint in server.yaml."
            )

        config = get_config(cfg.config_name)
        self.policy = create_trained_policy(
            config,
            cfg.checkpoint,
            pytorch_device=cfg.policy_device,
            sample_kwargs={"num_steps": cfg.sampling_steps},
        )
        if (
            cfg.vision_device
            and cfg.vision_device != cfg.policy_device
            and hasattr(self.policy._model, "configure_parallel_vision")
        ):
            self.policy._model.configure_parallel_vision(cfg.vision_device)

        self.policy._sample_actions = type(self.policy._model).sample_actions.__get__(self.policy._model)
        if cfg.compile_denoiser and hasattr(self.policy._model, "denoise_step"):
            self.policy._model.denoise_step = torch.compile(
                self.policy._model.denoise_step, mode="reduce-overhead"
            )

        with torch.cuda.device(cfg.sam_device):
            sam = build_sam2_tiny(
                device=cfg.sam_device,
                sam2_repo=cfg.sam_repo,
                sam2_ckpt=cfg.sam_ckpt,
            )
        if cfg.sam_encoder_device != cfg.sam_device:
            sam.image_encoder.to(cfg.sam_encoder_device)
            sam.sam_mask_decoder.conv_s0.to(cfg.sam_encoder_device)
            sam.sam_mask_decoder.conv_s1.to(cfg.sam_encoder_device)

        self.memory = StreamingSamMemory(sam, cfg.sam_device, cfg.sam_encoder_device)
        self.pipeline = SamPipeline(self.memory, cfg.sam_batch_size)
        self.metadata = {
            "protocol": "piper-tempo-snapshot-v2",
            "config": cfg.config_name,
            "checkpoint": str(cfg.checkpoint),
            "sam_ckpt": str(cfg.sam_ckpt),
            "action_shape": [16, 7],
            "action_units": "six absolute joint positions in radians; gripper width in metres",
            "fps": 30,
            "history_offsets": [-20, -10, 0],
            "motion_path": "/motion",
            "sampling_steps": cfg.sampling_steps,
            "policy_device": cfg.policy_device,
            "policy_vision_device": cfg.vision_device,
            "sam_memory_device": cfg.sam_device,
            "sam_encoder_device": cfg.sam_encoder_device,
            "sam_batch_size": cfg.sam_batch_size,
            "compile_denoiser": cfg.compile_denoiser,
        }
        logger.info("Warming up SAM2 and policy models with synthetic frames...")
        try:
            self.policy_executor.submit(self.warmup).result()
        except BaseException:
            self.pipeline.close()
            self.policy_executor.shutdown(wait=False)
            raise

    @torch.inference_mode()
    def warmup(self) -> None:
        batch = self.cfg.sam_batch_size
        total = max(6, ((6 + batch - 1) // batch) * batch)
        rng = np.random.default_rng(0)
        head_seq = [rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8) for _ in range(total)]
        wrist_seq = [rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8) for _ in range(3)]
        for first in range(0, total, batch):
            for idx in range(first, first + batch):
                self.pipeline.submit(idx, head_seq[idx])
            target = first + batch - 1
            for _ in range(240):
                self.pipeline.check()
                try:
                    self.memory.get(target, timeout=0.5)
                    break
                except TimeoutError:
                    continue
            else:
                self.pipeline.check()
                self.memory.get(target, timeout=1.0)

        observation = {
            "state": np.zeros(7, dtype=np.float32),
            "images": {
                "head": np.stack([head_seq[0], head_seq[2], head_seq[5]], axis=0),
                "left_wrist": np.stack(wrist_seq, axis=0),
            },
            "prompt": WARMUP_PROMPT,
            "sam2_tokens": self.memory.get(len(head_seq) - 1),
            "action_history": np.zeros((10, 7), dtype=np.float32),
            "action_history_is_pad": np.ones(10, dtype=bool),
        }
        for _ in range(2):
            result = self.policy.infer(observation)
            actions = np.asarray(result["actions"])
            if actions.shape != (16, 7) or not np.isfinite(actions).all():
                raise ValueError(f"Warmup returned invalid actions: {actions.shape}")
        self.reset()

    def reset(self) -> dict:
        with self.policy_lock, self.sam_lock:
            self.pipeline.close()
            self.memory.reset()
            self.pipeline = SamPipeline(self.memory, self.cfg.sam_batch_size)
            self.session = uuid.uuid4().hex
        logger.info("Session started: %s", self.session)
        return {"session": self.session, **self.metadata}

    def observe(self, request: dict) -> None:
        with self.sam_lock:
            if request["session"] != self.session:
                raise ValueError("Session has changed; restart the client")
            self.pipeline.submit(request["frame_id"], decode_jpeg(request["head"]), request["stamp"])

    def infer(self, request: dict, queued_at: float) -> dict:
        started = time.monotonic()
        with self.policy_lock, torch.inference_mode():
            acquired = time.monotonic()
            if request["session"] != self.session:
                raise ValueError("Session has changed; restart the client")
            self.pipeline.check()
            state = np.asarray(request["state"], dtype=np.float32)
            history = np.asarray(request["action_history"], dtype=np.float32)
            pad = np.asarray(request["action_history_is_pad"], dtype=bool)
            if state.shape != (7,) or history.shape != (10, 7) or pad.shape != (10,):
                raise ValueError("Expected state [7], action_history [10, 7], history padding [10]")
            images = {
                role: np.stack([decode_image(frame) for frame in request["images"][role]])
                for role in ("head", "left_wrist")
            }
            if any(image.shape[0] != 3 for image in images.values()):
                raise ValueError("Each camera must provide three history frames")
            decoded = time.monotonic()
            sam_tokens, sam_frame, sam_stamp = self.memory.latest_before(
                request["frame_id"], request["camera_receive_ns"]["head"] / 1e9
            )
            selected = time.monotonic()
            result = self.policy.infer(
                {
                    "state": state,
                    "images": images,
                    "prompt": request["prompt"],
                    "sam2_tokens": sam_tokens,
                    "action_history": history,
                    "action_history_is_pad": pad,
                }
            )
            predicted = time.monotonic()
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.shape != (16, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid model actions: {actions.shape}")
        server_timing = {
            "executor_queue_ms": 1000 * (started - queued_at),
            "policy_lock_ms": 1000 * (acquired - started),
            "decode_images_ms": 1000 * (decoded - acquired),
            "sam_select_ms": 1000 * (selected - decoded),
            "policy_ms": 1000 * (predicted - selected),
            "validate_result_ms": 1000 * (time.monotonic() - predicted),
        }
        logger.info(
            "Inference obs=%d sam=%d dropped=%d policy_ms=%.1f decode_ms=%.1f queue_ms=%.1f",
            request["frame_id"],
            sam_frame,
            self.pipeline.dropped,
            server_timing["policy_ms"],
            server_timing["decode_images_ms"],
            server_timing["executor_queue_ms"],
        )
        return {
            "session": request["session"],
            "frame_id": request["frame_id"],
            "observation_stamp": request["observation_stamp"],
            "camera_sequences": request["camera_sequences"],
            "sam_frame_id": sam_frame,
            "sam_stamp": sam_stamp,
            "actions": actions,
            "server_timing": server_timing,
            "policy_timing": result["policy_timing"],
        }

    async def connection(self, socket) -> None:
        packer = msgpack_numpy.Packer()
        try:
            if socket.request.path == "/motion":
                async for message in socket:
                    await asyncio.to_thread(self.observe, msgpack_numpy.unpackb(message))
                return
            metadata = await asyncio.to_thread(self.reset)
            await socket.send(packer.pack(metadata))
            async for message in socket:
                received = time.monotonic()
                observation = msgpack_numpy.unpackb(message)
                unpacked = time.monotonic()
                action = await asyncio.get_running_loop().run_in_executor(
                    self.policy_executor, self.infer, observation, unpacked
                )
                action["server_timing"]["unpack_ms"] = 1000 * (unpacked - received)
                action["server_timing"]["receive_to_result_ms"] = 1000 * (time.monotonic() - received)
                action["request_bytes"] = len(message)
                await socket.send(packer.pack(action))
        except Exception:
            logger.exception("Policy WebSocket connection error")
            try:
                await socket.send(traceback.format_exc())
                await socket.close(code=1011)
            except Exception:
                pass
            raise


async def run_server(cfg: ServerConfig) -> None:
    service = PiperService(cfg)
    try:
        async with serve(
            service.connection,
            cfg.host,
            cfg.port,
            compression=None,
            max_size=16 * 1024 * 1024,
            max_queue=2,
            ping_interval=None,
        ):
            status_dir = Path(cfg.status_dir)
            status_dir.mkdir(parents=True, exist_ok=True)
            ready = status_dir / ("server_ready.json" if cfg.port == 8000 else f"server_ready_{cfg.port}.json")
            ready.write_text(json.dumps({"pid": os.getpid(), **service.metadata}, indent=2) + "\n", encoding="utf-8")
            logger.info("TEMPO inference server listening on ws://%s:%d", cfg.host, cfg.port)
            await asyncio.Future()
    finally:
        service.pipeline.close()
        service.policy_executor.shutdown(wait=True)
