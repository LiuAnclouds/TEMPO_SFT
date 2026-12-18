<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo.svg">
  <img alt="TEMPO-SFT Logo" src="assets/logo.svg" width="320">
</picture>

<h3>Multi-Task Temporal-Memory VLA (pi0.5 + SAM2.1) for AgileX Piper</h3>

<p>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-059669" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Tasks-4%20Dynamic%20Pick%20%26%20Place-2563EB" alt="4 Tasks">
  <img src="https://img.shields.io/badge/Control-30%20Hz%20Dual--Cam-0F172A" alt="30 Hz Dual-Cam">
</p>

<p><strong>English</strong> | <a href="README_CN.md">简体中文</a></p>

</div>

**TEMPO-SFT** is a complete training, multi-GPU serving, and edge deployment package for **TEMPO** (SAM2.1 visual memory + multi-frame visual/action history on top of `pi0.5`), fine-tuned jointly across **4 dynamic real-world manipulation tasks** on the AgileX Piper 6-DOF arm.

Unlike single-purpose prototype scripts, the codebase cleanly separates lightweight edge robot control (`tempo_sft.robot` — starts immediately with Web UI, dual-camera recording, and zero GPU framework dependencies) from the 3-GPU WebSocket policy server (`tempo_sft.server`) and offline SFT data/training pipeline (`tempo_sft.data`, `tempo_sft.train`).

---

## Real-Robot 4-Task Showcase (4x Speedup)

All four demonstrations below were executed and recorded continuously on the physical AgileX Piper cell using the **Epoch 5** `pi05_piper_tempo` checkpoint, streaming 640×480 dual-view MJPG cameras at 30 Hz to the multi-GPU inference server (`0` dropped camera frames across all runs). Click any preview title to open the H.264 30 fps MP4 clip.

| Task 0 · [Full MP4](assets/videos/task0_4x.mp4) | Task 1 · [Full MP4](assets/videos/task1_4x.mp4) |
| :---: | :---: |
| <a href="assets/videos/task0_4x.mp4"><img src="assets/demos/task0_4x.webp" alt="Task 0 Demo" width="420"></a> | <a href="assets/videos/task1_4x.mp4"><img src="assets/demos/task1_4x.webp" alt="Task 1 Demo" width="420"></a> |
| **Green Block -> Green Cup** (`54.30 s`, `1,050` actions)<br/>*"Pick up the green rectangular block from the slowly moving blue plate and place it in the green paper cup."* | **Green Tube -> White Basket** (`55.54 s`, `1,072` actions)<br/>*"Pick up the green test tube and place it in the slowly moving white basket."* |

| Task 2 · [Full MP4](assets/videos/task2_4x.mp4) | Task 3 · [Full MP4](assets/videos/task3_4x.mp4) |
| :---: | :---: |
| <a href="assets/videos/task2_4x.mp4"><img src="assets/demos/task2_4x.webp" alt="Task 2 Demo" width="420"></a> | <a href="assets/videos/task3_4x.mp4"><img src="assets/demos/task3_4x.webp" alt="Task 3 Demo" width="420"></a> |
| **Cup -> Cup on Blue Plate** (`83.75 s`, `1,595` actions)<br/>*"Pick up the paper cup from the wooden table and stack it on top of the other paper cup on the slowly moving blue plate."* | **Red Sphere -> Red Cup** (`83.42 s`, `1,600` actions)<br/>*"Pick up the small red spherical block from the slowly moving blue plate and place it in the red paper cup."* |

### Real-Robot Telemetry Summary

| Task | Duration | Actions / Chunks | Head / Wrist Frames | Dropped | Max Cam Skew | SAM2 Lag (P50 / P95) | Policy GPU (P50 / P95) | End-to-End RTT (P50 / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Task 0** (`ep03`) | `54.30 s` | `1,050` / `65` | `1,624` / `1,625` | `0` | `23.5 ms` | `68.8` / `100.9 ms` | `143.5` / `191.8 ms` | `193.2` / `250.8 ms` |
| **Task 1** (`ep04`) | `55.54 s` | `1,072` / `66` | `1,663` / `1,663` | `0` | `22.7 ms` | `68.5` / `104.3 ms` | `148.6` / `196.3 ms` | `196.1` / `261.4 ms` |
| **Task 2** (`ep06`) | `83.75 s` | `1,595` / `99` | `2,505` / `2,505` | `0` | `<= 24.3 ms` | `99.1` / `100.7 ms` | `151.9` / `202.7 ms` | `211.9` / `254.4 ms` |
| **Task 3** (`ep08`) | `83.42 s` | `1,600` / `100` | `2,497` / `2,497` | `0` | `24.3 ms` | `68.2` / `109.3 ms` | `155.5` / `202.2 ms` | `206.1` / `259.1 ms` |

<p align="center">
  <img src="assets/latency_benchmark.png" alt="Real-Robot Edge-to-Server Inference Latency" width="840">
</p>

Every chunk prediction completes well inside the `533 ms` real-time budget of a `16`-step (`30 Hz`) action chunk (`P50 RTT <= 212 ms`, `P95 RTT <= 262 ms`).

---

## System Architecture

<p align="center">
  <img src="assets/architecture.png" alt="TEMPO-SFT End-to-End Architecture" width="880">
</p>

1. **Offline Data & SFT (`tempo_sft.data` + `tempo_sft.train`)**: Merges raw per-task LeRobot v2.1 folders into `piper_tempo_all`, extracts stride-`16` causal SAM2.1 tiny visual memory tokens (`.lat.npy` + `.npz`), validates dataloader parity, and trains `pi05_piper_tempo`.
2. **Multi-GPU Server (`tempo_sft.server`)**: Runs a dual-channel WebSocket service (`ws://127.0.0.1:8000`) — `/motion` encodes incoming `30 Hz` head frames on `cuda:3` and pushes them into a causal memory attention ring on `cuda:2`; `/infer` combines `3`-frame head/wrist image history (`[-20, -10, 0]`), `300`-tick action history summary (`10 x 1 s`), joint state, task prompt, and latest SAM2 memory tokens on `cuda:0` via `10`-step flow matching to emit `(16, 7)` float32 action chunks.
3. **Edge Robot Console (`tempo_sft.robot`)**: Captures synchronized `640x480 @ 30 Hz` head + wrist MJPG cameras, streams to `/motion` & `/infer`, drives the AgileX Piper arm via SocketCAN (`move_js` MIT mode), renders a responsive live dashboard on `:8765`, and exports synced `1280x480` dual-view H.264 MP4s automatically whenever the arm is idle.

---

## Dataset & Locked SFT Hyperparameters

### Training Dataset (`piper_tempo_all`)

- **Total size**: `233` episodes / `247,350` frames (`30 FPS`, `640x480` H.264 RGB, `7`-DOF joint+gripper states/actions).
- **Split by task**: Task 0 (`60 eps / 63,967 frames`), Task 1 (`58 eps / 57,123 frames`), Task 2 (`60 eps / 61,130 frames`), Task 3 (`55 eps / 65,130 frames`).
- **Asset statistics**: Normalization quantiles/means stored under `configs/pi05_piper_tempo/piper_tempo_all/norm_stats.json`.

### Model & Training Setup (`pi05_piper_tempo`)

| Parameter | Locked Value | Purpose |
| :--- | :--- | :--- |
| `model.config_name` | `pi05_piper_tempo` | Joint 4-task TEMPO `pi0.5` preset (`src/openpi/training/config.py`) |
| `action_horizon` / `action_dim` | `16` / `7` | `6` joint angles (rad) + `1` parallel gripper width (m) |
| `obs_history` / `stride_s` | `3` frames / `0.333 s` | History offsets `[-20, -10, 0]` @ `30 Hz` (`temporal_attn_period=4`) |
| `sam2_num_tokens` / `sam2_token_dim` | `64` / `256` | `8x8` pooled SAM2.1 Hiera Tiny visual memory tokens |
| `action_history_steps` | `10` steps (`10.0 s`) | `10` 1-second averages over trailing `300` control ticks |
| `max_token_len` | `72` | Covers longest task prompt (`64` real tokens) without extra padding waste |
| `batch_size` x `grad_accum_steps` | `32` x `4` (`128` effective) | Single 96 GB GPU (RTX PRO 6000) BF16 + fused AdamW |
| Learning Rate Schedule | `5e-5` peak -> `5e-6` decay | Cosine decay with `1,000` warmup steps, EMA `0.999`, grad clip `1.0` |
| `epochs` / Deployed Checkpoint | `7` spec / **Epoch 5 (`step 9,660`)** | `1,932` steps/epoch; Epoch 5 deployed cleanly (`loss ~0.0015–0.0019`, `0` NaN skips) |
| `sampling_steps` / `control_hz` | `10` steps / `30 Hz` | Flow-matching denoising steps & robot MIT loop rate |

---

## Repository Layout

```text
TEMPO_SFT/
├── pyproject.toml                   # Package metadata, role extras, and CLI entrypoints
├── configs/
│   ├── data.yaml                    # Dataset merge & SAM2 precomputation config
│   ├── train.yaml                   # SFT training & torchrun launcher config
│   ├── server.yaml                  # Multi-GPU WebSocket server config
│   ├── robot.yaml                   # Edge Piper console, cameras & task prompts
│   └── pi05_piper_tempo/piper_tempo_all/norm_stats.json
├── src/
│   ├── tempo_sft/
│   │   ├── config.py                # Typed config loaders (CLI > ENV > YAML > default)
│   │   ├── logger.py                # Unified leveled/colored stderr logger + Web ring buffer
│   │   ├── data/                    # merge.py, sam2_encoder.py, precompute.py, verify.py
│   │   ├── train/trainer.py         # torchrun SFT launcher wrapper
│   │   ├── server/                  # Multi-GPU SAM2 memory ring & WebSocket inference service
│   │   └── robot/                   # Lightweight edge controller, drivers, Web UI, MP4 exporter
│   ├── openpi/                      # TEMPO-modified OpenPI model, transforms & PyTorch training
│   └── openpi_client/               # Lightweight msgpack + WebSocket client
├── scripts/
│   ├── train_pytorch.py             # Distributed / single-node PyTorch SFT engine
│   └── compute_norm_stats.py        # Normalization stats extractor
├── assets/
│   ├── logo.svg, logo_dark.svg      # Vector branding
│   ├── architecture.png             # End-to-end architecture diagram
│   ├── latency_benchmark.png        # P50 / P95 measured real-robot latency chart
│   ├── demos/task{0..3}_4x.webp     # 4x compact animated WebP previews
│   └── videos/task{0..3}_4x.mp4     # 4x H.264 showcase videos
└── tests/                           # Unit & integration tests (config, logger, data, console, PyAV)
```

---

## Installation (Linux)

Dependencies are separated into `[train]`, `[server]`, and `[robot]` extras so the edge controller never pulls `torch`, `jax`, or `openpi`.

### A. GPU Server & Training Machine

1. **Clone and create a clean Python 3.10+ environment**:

```bash
git clone https://github.com/LiuAnclouds/TEMPO_SFT.git
cd TEMPO_SFT
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

2. **Install PyTorch CUDA (tested with `torch==2.8.0+cu128`) and install the role extra**:

```bash
pip install torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train]"    # or ".[server]" for inference-only deployment
```

3. **Apply OpenPI's `transformers` compatibility overlay** (patches SigLIP/Gemma AdaRMS hooks in the active environment):

```bash
TF_DIR=$(python -c "import transformers, pathlib; print(pathlib.Path(transformers.__file__).parent)")
cp -r src/openpi/models_pytorch/transformers_replace/* "$TF_DIR/"
```

4. **Clone SAM 2.1 and place checkpoints** (gitignored directories):

```bash
mkdir -p third_party checkpoints
git clone https://github.com/facebookresearch/sam2.git third_party/sam2
pip install --no-deps -e third_party/sam2

wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
# Place your pi05_piper_tempo Epoch 5 folder (model.safetensors + assets/) under checkpoints/epoch5/
```

### B. Edge Robot Machine (AgileX Piper Host)

1. **Install only lightweight edge packages**:

```bash
git clone https://github.com/LiuAnclouds/TEMPO_SFT.git
cd TEMPO_SFT
python -m venv .venv
source .venv/bin/activate
pip install -e ".[robot]"
```

2. **Verify SocketCAN and dual V4L2 cameras**:

```bash
sudo ip link set can-l-student type can bitrate 1000000 && sudo ip link set up can-l-student
ls -l /dev/v4l/by-id/
# Update cameras.head and cameras.left_wrist in configs/robot.yaml to match your device nodes
```

---

## Quick Start

All workflows use unified YAML defaults in `configs/`, overridable by CLI flags or environment variables (`CLI > ENV > YAML > default`).

### 1. Offline Data Prep & SFT Training

```bash
# Merge per-task LeRobot v2.1 folders into datasets/piper_tempo_all
tempo-merge --config configs/data.yaml

# Precompute SAM2.1 stride-16 temporal visual caches (.lat.npy/.npz)
tempo-precompute --config configs/data.yaml

# Sanity check merged dataset, normalization stats & dataloader shapes
tempo-verify --config configs/train.yaml

# Print exact torchrun launch command without starting training
tempo-train --config configs/train.yaml --print-command

# Launch multi-task SFT training
tempo-train --config configs/train.yaml --epochs 7
```

Sample output of `tempo-train --print-command`:

```text
23:40:36 | INFO     | train      | Training config=pi05_piper_tempo exp=piper_all_7ep epochs=7 micro_bs=32 grad_accum=4 eff_bs=128
/path/to/python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 /path/to/TEMPO_SFT/scripts/train_pytorch.py pi05_piper_tempo --exp-name piper_all_7ep --checkpoint-base-dir /path/to/TEMPO_SFT/checkpoints --assets-base-dir /path/to/TEMPO_SFT/configs --batch-size 32 --grad-accum-steps 4 --num-workers 12
```

### 2. Multi-GPU Inference Server & Network Smoke Test

Start the 3-GPU server on the GPU host:

```bash
tempo-server --config configs/server.yaml
```

If the edge robot host connects over SSH port forwarding (e.g. `ssh -N -L 8001:127.0.0.1:8000 gpu-host`), validate the full `/motion` + `/infer` WebSocket roundtrip without moving hardware:

```bash
tempo-e2e --config configs/robot.yaml --server-url ws://127.0.0.1:8001
```

### 3. Real-Robot Interactive 4-Task Console

Launch directly on the Piper edge host (enables the follower arm immediately on startup; opens Web UI on port `8765` and listens for terminal hotkeys):

```bash
tempo-console --config configs/robot.yaml
```

#### Interactive Controls (Terminal Keyboard & Web UI)

| Key / Button | When Active | Action |
| :--- | :--- | :--- |
| `1` `2` `3` `4` | Idle | Start closed-loop inference for Task 0 / 1 / 2 / 3 (+ auto dual-cam recording if `Rec:ON`) |
| `V` | Idle | Toggle synchronized dual-camera `.mjpgbin` recording (`ON` / `OFF`) |
| `Space` | Running / Moving | Immediately stop policy control, hold current arm pose, and queue MP4 export |
| `C` / `F` | Running | Mark episode `success` / `failure`, hold arm pose, save metadata & queue MP4 export |
| `X` | Running / Moving | Abort episode (or home move), hold pose, and discard MP4 export |
| `R` | Idle | Smooth cosine return (`<= 25 deg/s`) back to initial startup pose (cancel anytime with `Space`/`X`) |
| `Q` | Any | Safely stop motion, hold pose, flush pending idle H.264 exports, and exit |

---

## Configuration Reference

| File | Key Section | Main Fields |
| :--- | :--- | :--- |
| [configs/data.yaml](configs/data.yaml) | `dataset`, `sam2`, `logging` | `raw_dir`, `merged_dir`, `workers`, `skip_video_check`, `repo`, `checkpoint`, `cache_dir`, `device` |
| [configs/train.yaml](configs/train.yaml) | `experiment`, `paths`, `training` | `config_name`, `exp_name`, `checkpoint_base_dir`, `assets_base_dir`, `lerobot_home`, `data_root`, `epochs`, `batch_size`, `grad_accum_steps`, `rolling_save_steps`, `fused_adamw`, `skip_masked_cams` |
| [configs/server.yaml](configs/server.yaml) | `model`, `network`, `devices`, `inference` | `checkpoint`, `sam_ckpt`, `host`, `port`, `devices.{policy,vision,sam_memory,sam_encoder}`, `sampling_steps`, `sam_batch_size`, `compile_denoiser` |
| [configs/robot.yaml](configs/robot.yaml) | `endpoint`, `robot`, `cameras`, `web`, `recording`, `tasks` | `server_url`, `can_interface`, `control_hz`, `head`, `left_wrist`, `web.{enabled,host,port}`, `recording.{output_dir,auto_record,crf,threads}`, `tasks.{0..3}` |

All CLI tools support `--debug` and `NO_COLOR=1` (standard ANSI disable). Invalid `--config` paths fail loudly with `FileNotFoundError`.

---

## Testing

```bash
python -m unittest discover -s tests -v
```

- `tests/test_config_and_logger.py`: CLI > ENV > YAML priority (`False`/`0` preservation), logger formatting & `NO_COLOR=1`, asset layout, and verification that `tempo_sft.robot` never imports GPU frameworks.
- `tests/test_data_pipeline.py`: Synthetic multi-task LeRobot v2.1 merge + `.mjpgbin` timestamp sync & gap-hold checks.
- `tests/test_robot_console.py`: Direct-enable console startup, Flask Web UI routes & security, mock WebSocket closed-loop execution, and PyAV H.264 MP4 export.

---

## License & Third-Party Notices

Licensed under the [Apache License 2.0](LICENSE). Gemma model weights and compatibility modules remain subject to [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt). Full upstream attributions live in [THIRD_PARTY.md](THIRD_PARTY.md).
