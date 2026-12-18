from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import logging
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from tempo_sft.data.sam2_encoder import preprocess_video_to_sam2_input

logger = logging.getLogger("tempo_sft.server.sam2")


class StreamingSamMemory:
    def __init__(self, model, device: str, encoder_device: str | None = None) -> None:
        self.model = model
        self.device = device
        self.encoder_device = encoder_device or device
        self.condition = threading.Condition()
        self.reset()

    def reset(self) -> None:
        with self.condition:
            self.outputs = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
            self.tokens: OrderedDict = OrderedDict()
            self.next_frame = 0
            self.condition.notify_all()

    @torch.inference_mode()
    def encode_batch(self, frames):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            images = preprocess_video_to_sam2_input(np.stack(frames), device=self.encoder_device)
            backbone = self.model.image_encoder(images)
            _, features, positions, sizes = self.model._prepare_backbone_features(backbone)
            return [features[-1]], [positions[-1]], sizes[-1:], images.dtype

    @torch.inference_mode()
    def push_features(self, frame_id: int, features, positions, sizes, dtype, source_frame=None, source_stamp=None):
        if frame_id != self.next_frame:
            raise ValueError(f"Expected frame {self.next_frame}, received {frame_id}")
        model = self.model
        with torch.autocast("cuda", dtype=torch.bfloat16):
            conditioned = model._prepare_memory_conditioned_features(
                frame_idx=frame_id,
                is_init_cond_frame=(frame_id == 0),
                current_vision_feats=features[-1:],
                current_vision_pos_embeds=positions[-1:],
                feat_sizes=sizes[-1:],
                output_dict=self.outputs,
                num_frames=max(frame_id + 1, model.max_obj_ptrs_in_encoder),
                track_in_reverse=False,
            )
            tokens = F.adaptive_avg_pool2d(conditioned, (8, 8))
            tokens = tokens[0].flatten(1).T.float()
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.device))
            score = torch.ones((1, 1), device=self.device, dtype=dtype)
            memory, memory_positions = model._encode_new_memory(
                current_vision_feats=features,
                feat_sizes=sizes,
                pred_masks_high_res=torch.full(
                    (1, 1, model.image_size, model.image_size), 10.0, device=self.device, dtype=dtype
                ),
                object_score_logits=score,
                is_mask_from_pts=False,
            )
        slot = "cond_frame_outputs" if frame_id == 0 else "non_cond_frame_outputs"
        self.outputs[slot][frame_id] = {
            "maskmem_features": memory,
            "maskmem_pos_enc": memory_positions,
            "obj_ptr": torch.zeros(1, model.hidden_dim, device=self.device, dtype=dtype),
            "object_score_logits": score,
        }
        keep = max(
            model.max_obj_ptrs_in_encoder,
            model.num_maskmem * model.memory_temporal_stride_for_eval + 2,
        )
        for old in list(self.outputs["non_cond_frame_outputs"]):
            if old < frame_id - keep:
                del self.outputs["non_cond_frame_outputs"][old]
        with self.condition:
            self.tokens[frame_id] = (
                tokens,
                ready,
                frame_id if source_frame is None else source_frame,
                frame_id / 30 if source_stamp is None else source_stamp,
            )
            while len(self.tokens) > 120:
                self.tokens.popitem(last=False)
            self.next_frame += 1
            self.condition.notify_all()
        return tokens

    def get_tensor(self, frame_id: int, timeout: float = 30.0):
        deadline = time.monotonic() + timeout
        with self.condition:
            while frame_id not in self.tokens:
                if self.next_frame > frame_id:
                    raise KeyError(f"SAM frame {frame_id} has already been evicted")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for SAM frame {frame_id}")
                self.condition.wait(remaining)
            tokens, ready, _, _ = self.tokens[frame_id]
        ready.synchronize()
        return tokens

    def get(self, frame_id: int, timeout: float = 30.0) -> np.ndarray:
        return self.get_tensor(frame_id, timeout).cpu().numpy().copy()

    def latest_before(self, source_frame: int, source_stamp: float, min_wait: float = 0.0):
        deadline = time.monotonic() + min_wait
        with self.condition:
            while not self.tokens:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("No SAM frame has been encoded yet")
                self.condition.wait(remaining)
            candidates = [item for item in self.tokens.values() if item[2] <= source_frame]
            tokens, ready, frame_id, stamp = candidates[-1] if candidates else next(iter(self.tokens.values()))
        ready.synchronize()
        return tokens.cpu().numpy().copy(), frame_id, stamp


class SamPipeline:
    def __init__(self, memory: StreamingSamMemory, batch_size: int = 2) -> None:
        self.memory = memory
        self.batch_size = batch_size
        self.frames: deque = deque()
        self.frame_condition = threading.Condition()
        self.features: queue.Queue = queue.Queue(maxsize=4)
        self.stop = threading.Event()
        self.last_source_frame = -1
        self.next_internal_frame = 0
        self.dropped = 0
        self.encoder_stream = torch.cuda.Stream(device=memory.encoder_device)
        self.memory_stream = torch.cuda.Stream(device=memory.device)
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.jobs = [self.pool.submit(self.encode), self.pool.submit(self.attend)]

    def check(self) -> None:
        for job in self.jobs:
            if job.done():
                error = job.exception()
                if error is not None:
                    raise error
                if not self.stop.is_set():
                    raise RuntimeError("SAM worker exited unexpectedly")

    def submit(self, frame_id: int, rgb: np.ndarray, stamp: float | None = None) -> int:
        self.check()
        if frame_id <= self.last_source_frame or (self.last_source_frame < 0 and frame_id != 0):
            raise ValueError(f"SAM source frames must start at 0 and increase: {frame_id}")
        with self.frame_condition:
            if len(self.frames) >= max(2, self.batch_size):
                if self.frames[0][0] == 0:
                    del self.frames[-1]
                else:
                    self.frames.popleft()
                self.dropped += 1
            self.frames.append((frame_id, frame_id / 30 if stamp is None else stamp, rgb))
            self.last_source_frame = frame_id
            self.frame_condition.notify_all()
        return self.memory.next_frame - 1

    def encode(self) -> None:
        while not self.stop.is_set():
            with self.frame_condition:
                self.frame_condition.wait_for(lambda: self.frames or self.stop.is_set())
                if self.stop.is_set():
                    return
                batch = [self.frames.popleft() for _ in range(min(self.batch_size, len(self.frames)))]
            first = self.next_internal_frame
            self.next_internal_frame += len(batch)
            started = time.monotonic()
            with torch.cuda.stream(self.encoder_stream):
                features = self.memory.encode_batch([frame for _, _, frame in batch])
                ready = torch.cuda.Event()
                ready.record(self.encoder_stream)
            ready.synchronize()
            if batch[0][0] % 60 < self.batch_size:
                logger.info(
                    "SAM encoder frame=%d batch=%d ms=%.1f pending=%d",
                    batch[0][0],
                    len(batch),
                    1000 * (time.monotonic() - started),
                    len(self.frames),
                )
            while not self.stop.is_set():
                try:
                    self.features.put(
                        (first, features, [(frame, stamp) for frame, stamp, _ in batch], ready),
                        timeout=0.05,
                    )
                    break
                except queue.Full:
                    continue

    def attend(self) -> None:
        while not self.stop.is_set():
            try:
                first, (features, positions, sizes, dtype), sources, ready = self.features.get(timeout=0.05)
            except queue.Empty:
                continue
            with torch.cuda.stream(self.memory_stream):
                self.memory_stream.wait_event(ready)
                copied_features = [value.to(self.memory.device, non_blocking=True) for value in features]
                copied_positions = [value.to(self.memory.device, non_blocking=True) for value in positions]
                for tensor in [*features, *positions]:
                    tensor.record_stream(torch.cuda.current_stream(tensor.device))
                for tensor in [*copied_features, *copied_positions]:
                    tensor.record_stream(self.memory_stream)
            features, positions = copied_features, copied_positions
            for i, (source_frame, source_stamp) in enumerate(sources):
                started = time.monotonic()
                with torch.cuda.stream(self.memory_stream):
                    self.memory.push_features(
                        first + i,
                        [f[:, i : i + 1].contiguous() for f in features],
                        [p[:, i : i + 1].contiguous() for p in positions],
                        sizes,
                        dtype,
                        source_frame,
                        source_stamp,
                    )
                if (first + i) % 60 == 0:
                    logger.info("SAM memory frame=%d ms=%.1f", first + i, 1000 * (time.monotonic() - started))
            self.memory_stream.synchronize()

    def close(self) -> None:
        self.stop.set()
        with self.frame_condition:
            self.frame_condition.notify_all()
        self.pool.shutdown(wait=True)
        for job in self.jobs:
            job.result()
