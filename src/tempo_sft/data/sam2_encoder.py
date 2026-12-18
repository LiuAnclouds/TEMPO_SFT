from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SAM2_CFG = "configs/sam2.1/sam2.1_hiera_t.yaml"
LATENT_GRID = 8
LATENT_DIM = 256
SAM2_INPUT_SIZE = 1024


def ensure_sam2_on_path(sam2_repo: Path) -> None:
    repo_str = str(Path(sam2_repo).resolve())
    if repo_str not in sys.path[:3]:
        sys.path.insert(0, repo_str)


def build_sam2_tiny(
    device: str = "cuda",
    *,
    sam2_repo: Path | str = "third_party/sam2",
    sam2_ckpt: Path | str = "checkpoints/sam2.1_hiera_tiny.pt",
):
    repo = Path(sam2_repo).resolve()
    ckpt = Path(sam2_ckpt).resolve()
    if not repo.is_dir():
        raise FileNotFoundError(
            f"SAM2 repository not found: {repo}. Clone facebookresearch/sam2 or update sam2.repo in config."
        )
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"SAM2 checkpoint not found: {ckpt}. Download sam2.1_hiera_tiny.pt or update sam2.checkpoint in config."
        )
    ensure_sam2_on_path(repo)
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(SAM2_CFG, str(ckpt), device=device).eval()


def full_frame_mask(size: int, device: str | torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.full((1, 1, size, size), 10.0, device=device, dtype=dtype)


@torch.no_grad()
def stream_extract(
    model,
    frames_bchw01: torch.Tensor,
    *,
    grid: int = LATENT_GRID,
    use_full_frame_mask: bool = True,
) -> torch.Tensor:
    assert frames_bchw01.dim() == 4 and frames_bchw01.shape[1] == 3
    num_frames = frames_bchw01.shape[0]
    device = frames_bchw01.device
    output_dict: dict[str, dict] = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
    outputs = []
    size = model.image_size

    for t in range(num_frames):
        x = frames_bchw01[t : t + 1]
        backbone = model.forward_image(x)
        _, vf, vp, fs = model._prepare_backbone_features(backbone)
        pix = model._prepare_memory_conditioned_features(
            frame_idx=t,
            is_init_cond_frame=(t == 0),
            current_vision_feats=vf[-1:],
            current_vision_pos_embeds=vp[-1:],
            feat_sizes=fs[-1:],
            output_dict=output_dict,
            num_frames=num_frames,
            track_in_reverse=False,
        )
        pooled = F.adaptive_avg_pool2d(pix, (grid, grid))
        outputs.append(pooled.squeeze(0).float().cpu())

        if use_full_frame_mask:
            mask = full_frame_mask(size, device=device, dtype=x.dtype)
            mm_feats, mm_pos = model._encode_new_memory(
                current_vision_feats=vf,
                feat_sizes=fs,
                pred_masks_high_res=mask,
                object_score_logits=torch.tensor([[1.0]], device=device, dtype=x.dtype),
                is_mask_from_pts=False,
            )
            slot = "cond_frame_outputs" if t == 0 else "non_cond_frame_outputs"
            output_dict[slot][t] = {
                "maskmem_features": mm_feats,
                "maskmem_pos_enc": mm_pos,
                "obj_ptr": torch.zeros(1, model.hidden_dim, device=device, dtype=x.dtype),
                "object_score_logits": torch.tensor([[1.0]], device=device, dtype=x.dtype),
            }
    return torch.stack(outputs, dim=0)


def preprocess_video_to_sam2_input(video_thwc_uint8: np.ndarray, device: str = "cuda") -> torch.Tensor:
    t_len = video_thwc_uint8.shape[0]
    resized = np.empty((t_len, SAM2_INPUT_SIZE, SAM2_INPUT_SIZE, 3), dtype=np.uint8)
    for idx in range(t_len):
        resized[idx] = cv2.resize(
            video_thwc_uint8[idx], (SAM2_INPUT_SIZE, SAM2_INPUT_SIZE), interpolation=cv2.INTER_LINEAR
        )
    tensor = torch.from_numpy(resized).permute(0, 3, 1, 2).contiguous()
    return tensor.to(device=device, dtype=torch.bfloat16) / 255.0
