<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo.svg">
  <img alt="TEMPO-SFT Logo" src="assets/logo.svg" width="320">
</picture>

<h3>面向 AgileX Piper 四任务操作的多视角时序记忆 VLA（pi0.5 + SAM2.1）全流程工程</h3>

<p>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-059669" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Tasks-4%20动态抓取放置任务-2563EB" alt="4 Tasks">
  <img src="https://img.shields.io/badge/Control-30%20Hz%20双目真机控制-0F172A" alt="30 Hz Dual-Cam">
</p>

<p><a href="README.md">English</a> | <strong>简体中文</strong></p>

</div>

**TEMPO-SFT** 是基于 `pi0.5` 与 `SAM2.1` 时序视觉记忆模块（TEMPO：多帧历史图像 + 因果 SAM2 记忆池 + 10 秒历史动作摘要）在 AgileX Piper 6 轴机械臂上完成 **4 任务联合监督微调（SFT）与真机部署** 的工程仓库。

仓库按运行角色拆分为互不干扰的模块：边缘机械臂控制台（`tempo_sft.robot`，启动即直接使能机械臂并开启 Web 看板与双视角录屏，不依赖 `torch`/`jax`/`openpi`）、多卡 WebSocket 推理服务端（`tempo_sft.server`），以及离线数据合并、SAM2 特征预计算与微调训练套件（`tempo_sft.data`、`tempo_sft.train`）。

---

## 真机 4 任务实测展示（4 倍速压缩版）

以下 4 条结果均使用 **Epoch 5** `pi05_piper_tempo` 权重在真实 AgileX Piper 机械臂连续录制完成。边缘端以 `640x480 @ 30 Hz` 采集头部固定相机与腕部相机画面并实时推理，全程 **`0` 丢帧**。点击任务标题可观看 30 fps 完整 H.264 MP4 视频。

| Task 0 · [完整 MP4](assets/videos/task0_4x.mp4) | Task 1 · [完整 MP4](assets/videos/task1_4x.mp4) |
| :---: | :---: |
| <a href="assets/videos/task0_4x.mp4"><img src="assets/demos/task0_4x.webp" alt="Task 0 实机演示" width="420"></a> | <a href="assets/videos/task1_4x.mp4"><img src="assets/demos/task1_4x.webp" alt="Task 1 实机演示" width="420"></a> |
| **绿方块放入绿纸杯**（`54.30 s`，`1,050` 步动作）<br/>*"Pick up the green rectangular block from the slowly moving blue plate and place it in the green paper cup."* | **绿试管放入移动白篮**（`55.54 s`，`1,072` 步动作）<br/>*"Pick up the green test tube and place it in the slowly moving white basket."* |

| Task 2 · [完整 MP4](assets/videos/task2_4x.mp4) | Task 3 · [完整 MP4](assets/videos/task3_4x.mp4) |
| :---: | :---: |
| <a href="assets/videos/task2_4x.mp4"><img src="assets/demos/task2_4x.webp" alt="Task 2 实机演示" width="420"></a> | <a href="assets/videos/task3_4x.mp4"><img src="assets/demos/task3_4x.webp" alt="Task 3 实机演示" width="420"></a> |
| **纸杯叠放到移动蓝盘纸杯上**（`83.75 s`，`1,595` 步动作）<br/>*"Pick up the paper cup from the wooden table and stack it on top of the other paper cup on the slowly moving blue plate."* | **红球放入移动红纸杯**（`83.42 s`，`1,600` 步动作）<br/>*"Pick up the small red spherical block from the slowly moving blue plate and place it in the red paper cup."* |

### 真机推理与采集耗时实测

| 任务 | 耗时 | 执行动作 / 块数 | 头 / 腕相机帧数 | 丢帧 | 最大相机时间差 | SAM2 延迟 (P50 / P95) | GPU 推理耗时 (P50 / P95) | 端到端往返 RTT (P50 / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Task 0** (`ep03`) | `54.30 s` | `1,050` / `65` | `1,624` / `1,625` | `0` | `23.5 ms` | `68.8` / `100.9 ms` | `143.5` / `191.8 ms` | `193.2` / `250.8 ms` |
| **Task 1** (`ep04`) | `55.54 s` | `1,072` / `66` | `1,663` / `1,663` | `0` | `22.7 ms` | `68.5` / `104.3 ms` | `148.6` / `196.3 ms` | `196.1` / `261.4 ms` |
| **Task 2** (`ep06`) | `83.75 s` | `1,595` / `99` | `2,505` / `2,505` | `0` | `<= 24.3 ms` | `99.1` / `100.7 ms` | `151.9` / `202.7 ms` | `211.9` / `254.4 ms` |
| **Task 3** (`ep08`) | `83.42 s` | `1,600` / `100` | `2,497` / `2,497` | `0` | `24.3 ms` | `68.2` / `109.3 ms` | `155.5` / `202.2 ms` | `206.1` / `259.1 ms` |

<p align="center">
  <img src="assets/latency_benchmark.png" alt="4 任务端到端实机推理延迟对比" width="840">
</p>

16 步动作块在 30 Hz 下可执行 `533.3 ms`，实测端到端中位往返延迟稳定在 `193–212 ms`、95 分位控制在 `251–262 ms` 以内，推理远快于动作消费速度。

---

## 系统架构

<p align="center">
  <img src="assets/architecture.png" alt="TEMPO-SFT 整体系统架构图" width="880">
</p>

1. **离线数据与微调管线（`tempo_sft.data` + `tempo_sft.train`）**：将 4 个单任务 LeRobot v2.1 数据集合并为 `piper_tempo_all`，以步长 `16` 滑窗提取 `SAM2.1 Hiera Tiny` 视觉记忆缓存（`.lat.npy` + `.npz`），检查数据加载一致性后启动 `pi05_piper_tempo` 微调。
2. **多卡 WebSocket 推理服务端（`tempo_sft.server`）**：通过双通道并发运行——`/motion` 接收边缘端以 `30 Hz` 推送的头部 JPEG，经 `cuda:3` 编码并在 `cuda:2` 按严格帧序刷新因果记忆环；`/infer` 将最近 `3` 帧双视角历史（`[-20, -10, 0]`）、最近 `300` 步动作均值摘要（`10 x 1 s`）、关节状态、任务文本与最新 SAM2 记忆池送入 `cuda:0`，用 `10` 步 flow matching 输出 `(16, 7)` 绝对动作块。
3. **边缘端机械臂控制台（`tempo_sft.robot`）**：本地以 `640x480 @ 30 Hz` 同步采集头/腕双目 MJPG 画面，通过 SocketCAN（`move_js` MIT 模式）控制 Piper 从臂，并在 `:8765` 提供网页仪表盘与键盘快捷键；机械臂空闲期间自动在后台把双路 `.mjpgbin` 转码为时间同步的 `1280x480` H.264 MP4。

---

## 数据集与核心训练参数

### 联合微调数据集（`piper_tempo_all`）

- **总规模**：`233` 条轨迹 / `247,350` 帧（`30 FPS`，`640x480` H.264 RGB，`7` 维关节角度与夹爪状态/动作）。
- **分任务统计**：Task 0（`60` 条 / `63,967` 帧）、Task 1（`58` 条 / `57,123` 帧）、Task 2（`60` 条 / `61,130` 帧）、Task 3（`55` 条 / `65,130` 帧）；原始 `external` / `left` 视角映射为 `observation.images.head` 与 `observation.images.left_wrist`。
- **归一化参数**：`configs/pi05_piper_tempo/piper_tempo_all/norm_stats.json`。

### 模型与训练超参数（`pi05_piper_tempo`）

| 参数项 | 锁定值 | 说明 |
| :--- | :--- | :--- |
| `model.config_name` | `pi05_piper_tempo` | 4 任务联合 TEMPO `pi0.5` 配置预设（`src/openpi/training/config.py`） |
| `action_horizon` / `action_dim` | `16` / `7` | 6 轴关节弧度（rad）+ 1 维夹爪开合宽度（m） |
| `obs_history` / `stride_s` | `3` 帧 / `0.333 s` | 取样偏移 `[-20, -10, 0]` @ `30 Hz`，每 `4` 层注入一次时序注意力 |
| `sam2_num_tokens` / `sam2_token_dim` | `64` / `256` | `8x8` 空间池化后的 SAM2.1 Tiny 记忆特征 token |
| `action_history_steps` | `10` 步（`10.0 s`） | 对前 `300` 步历史动作按每秒取均值拼装成 `10x7` 摘要 |
| `max_token_len` | `72` | 覆盖最长任务文本与状态串（`64` 真实 token），减少前缀全掩码填充开销 |
| `batch_size` x `grad_accum_steps` | `32` x `4`（等效 `128`） | 单张 96 GB GPU（RTX PRO 6000）BF16 + `fused_adamw=true` |
| 学习率与正则 | 峰值 `5e-5` -> 末段 `5e-6` | 余弦退火、`warmup=1,000`、`EMA=0.999`、梯度裁剪 `1.0` |
| 训练轮数与部署权重 | 7 轮配置 / **Epoch 5 (`step 9,660`)** | 每轮 `1,932` 步；真机部署使用 Epoch 5（训练 loss ~`0.0015–0.0019`，grad_norm ~`0.04`，`0` 次 NaN 跳过） |
| 推理设置 | `10` 步去噪 / `30 Hz` 控制 | 服务端 `torch.compile(reduce-overhead)` 加速 |

---

## 目录结构

```text
TEMPO_SFT/
├── pyproject.toml                   # 依赖分组、包配置与 7 个 CLI 命令入口
├── configs/
│   ├── data.yaml                    # 数据合并与 SAM2 预计算配置
│   ├── train.yaml                   # SFT 微调启动配置
│   ├── server.yaml                  # 多卡 WebSocket 推理服务端配置
│   ├── robot.yaml                   # Piper 真机控制、双目相机与 4 任务文本配置
│   └── pi05_piper_tempo/piper_tempo_all/norm_stats.json
├── src/
│   ├── tempo_sft/
│   │   ├── config.py                # 类型化配置加载器（遵循 CLI > ENV > YAML > default）
│   │   ├── logger.py                # 统一英文分级彩色 stderr 日志 + Web 环形缓冲
│   │   ├── data/                    # merge.py, sam2_encoder.py, precompute.py, verify.py
│   │   ├── train/trainer.py         # torchrun SFT 启动器
│   │   ├── server/                  # 多卡 SAM2 记忆环与 WebSocket 推理服务
│   │   └── robot/                   # 轻量边缘控制台、机械臂驱动、Web UI、PyAV MP4 导出器
│   ├── openpi/                      # 集成 TEMPO 模块的 OpenPI 模型与训练代码
│   └── openpi_client/               # 轻量级 msgpack + WebSocket 客户端
├── scripts/
│   ├── train_pytorch.py             # PyTorch 分布式/单机训练主循环
│   └── compute_norm_stats.py        # 数据集归一化统计量计算脚本
├── assets/
│   ├── logo.svg, logo_dark.svg      # 矢量项目图标
│   ├── architecture.png             # 端到端系统架构图
│   ├── latency_benchmark.png        # 4 任务真机推理延迟柱状图
│   ├── demos/task{0..3}_4x.webp     # 4 倍速轻量动图预览
│   └── videos/task{0..3}_4x.mp4     # 4 倍速完整 H.264 演示视频
└── tests/                           # 单元测试与模拟真机验证用例
```

---

## 原生环境安装（Linux）

依赖按端分离为 `[train]`、`[server]` 与 `[robot]`，机械臂边缘端无需安装 `torch`、`jax` 或 `openpi`。

### A. GPU 训练 / 推理主机

1. **克隆仓库并建立 Python 3.10+ 虚拟环境**：

```bash
git clone https://github.com/LiuAnclouds/TEMPO_SFT.git
cd TEMPO_SFT
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

2. **安装 CUDA 版 PyTorch（实测 `torch==2.8.0+cu128`）并按需安装功能分组**：

```bash
pip install torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train]"    # 若仅运行推理服务端，改用 pip install -e ".[server]"
```

3. **覆盖 OpenPI 所需的 `transformers` 兼容补丁**（用于 SigLIP 与 Gemma AdaRMS）：

```bash
TF_DIR=$(python -c "import transformers, pathlib; print(pathlib.Path(transformers.__file__).parent)")
cp -r src/openpi/models_pytorch/transformers_replace/* "$TF_DIR/"
```

4. **准备 SAM 2.1 仓库与模型权重**：

```bash
mkdir -p third_party checkpoints
git clone https://github.com/facebookresearch/sam2.git third_party/sam2
pip install --no-deps -e third_party/sam2

wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
# 将训练好的 Epoch 5 权重文件夹（含 model.safetensors 与 assets/）放到 checkpoints/epoch5/
```

### B. 边缘机械臂主机（AgileX Piper 控臂端）

1. **仅安装轻量机械臂控制与视频导出依赖**：

```bash
git clone https://github.com/LiuAnclouds/TEMPO_SFT.git
cd TEMPO_SFT
python -m venv .venv
source .venv/bin/activate
pip install -e ".[robot]"
```

2. **启用 SocketCAN 并核对相机设备路径**：

```bash
sudo ip link set can-l-student type can bitrate 1000000 && sudo ip link set up can-l-student
ls -l /dev/v4l/by-id/
# 将输出的双目设备节点填入 configs/robot.yaml 的 cameras.head 与 cameras.left_wrist
```

---

## 快速上手

所有命令默认读取 `configs/` 下对应 YAML 文件，覆盖优先级为 `命令行参数 > 环境变量 > YAML 配置 > 默认值`。

### 1. 离线数据整理与 SFT 训练

```bash
# 合并 4 个单任务 LeRobot v2.1 文件夹至 datasets/piper_tempo_all
tempo-merge --config configs/data.yaml

# 预计算 SAM2.1 滑窗视觉记忆缓存（.lat.npy/.npz）
tempo-precompute --config configs/data.yaml

# 端到端校验合并数据集、归一化统计量与 batch 形状
tempo-verify --config configs/train.yaml

# 仅打印解析后的 torchrun 启动命令，不实际运行训练
tempo-train --config configs/train.yaml --print-command

# 正式启动训练
tempo-train --config configs/train.yaml --epochs 7
```

`tempo-train --print-command` 实际终端输出示例：

```text
23:40:36 | INFO     | train      | Training config=pi05_piper_tempo exp=piper_all_7ep epochs=7 micro_bs=32 grad_accum=4 eff_bs=128
/path/to/python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 /path/to/TEMPO_SFT/scripts/train_pytorch.py pi05_piper_tempo --exp-name piper_all_7ep --checkpoint-base-dir /path/to/TEMPO_SFT/checkpoints --assets-base-dir /path/to/TEMPO_SFT/configs --batch-size 32 --grad-accum-steps 4 --num-workers 12
```

### 2. 启动多卡推理服务与双机链路冒烟检查

在 GPU 服务器上启动服务端：

```bash
tempo-server --config configs/server.yaml
```

若边缘机通过 SSH 隧道连接服务端（例如 `ssh -N -L 8001:127.0.0.1:8000 gpu-host`），先用 `tempo-e2e` 验证 `/motion` + `/infer` 通信正常（不会驱动电机）：

```bash
tempo-e2e --config configs/robot.yaml --server-url ws://127.0.0.1:8001
```

### 3. 启动真机 4 任务交互控制台

在机械臂边缘端执行（启动即直接使能从臂并待命，同时在 `8765` 端口提供网页控制台）：

```bash
tempo-console --config configs/robot.yaml
```

#### 按键与网页控制台操作一览

| 按键 / 按钮 | 生效阶段 | 功能说明 |
| :--- | :--- | :--- |
| `1` `2` `3` `4` | 待机阶段 | 直接启动 Task 0 / 1 / 2 / 3 推理控制（录屏开启时同步采集双路原生 `.mjpgbin`） |
| `V` | 待机阶段 | 切换双视角自动录屏开关（开启 / 关闭） |
| `Space` | 运行 / 回起点 | 立即中断策略或回程，稳定保持当前机械臂姿态，并将录像加入空闲导出队列 |
| `C` / `F` | 运行阶段 | 标注本条成功（`success`）/ 失败（`failure`），停臂保持姿态并保存全部记录与视频 |
| `X` | 运行 / 回起点 | 中止当前运行并放弃 MP4 导出 |
| `R` | 待机阶段 | 以不超过 `25 deg/s` 的平滑余弦插值回到启动位姿（途中可按 `Space` / `X` 取消） |
| `Q` | 任意阶段 | 停臂保持当前姿态，等待后台队列把全部未完成的 MP4 导出结束后退出 |

---

## 配置文件说明

| 配置文件 | 分组结构 | 核心字段 |
| :--- | :--- | :--- |
| [configs/data.yaml](configs/data.yaml) | `dataset`, `sam2`, `logging` | `raw_dir`, `merged_dir`, `workers`, `skip_video_check`, `repo`, `checkpoint`, `cache_dir`, `device` |
| [configs/train.yaml](configs/train.yaml) | `experiment`, `paths`, `training` | `config_name`, `exp_name`, `checkpoint_base_dir`, `assets_base_dir`, `lerobot_home`, `data_root`, `epochs`, `batch_size`, `grad_accum_steps`, `rolling_save_steps`, `fused_adamw`, `skip_masked_cams` |
| [configs/server.yaml](configs/server.yaml) | `model`, `network`, `devices`, `inference` | `checkpoint`, `sam_ckpt`, `host`, `port`, `devices.{policy,vision,sam_memory,sam_encoder}`, `sampling_steps`, `sam_batch_size`, `compile_denoiser` |
| [configs/robot.yaml](configs/robot.yaml) | `endpoint`, `robot`, `cameras`, `web`, `recording`, `tasks` | `server_url`, `can_interface`, `control_hz`, `head`, `left_wrist`, `web.{enabled,host,port}`, `recording.{output_dir,auto_record,crf,threads}`, `tasks.{0..3}` |

全部 CLI 命令支持 `--debug` 开启 `DEBUG` 日志以及 `NO_COLOR=1` 禁用终端 ANSI 颜色；指定不存在的 `--config` 文件会直接抛出 `FileNotFoundError`。

---

## 运行测试

```bash
python -m unittest discover -s tests -v
```

- `tests/test_config_and_logger.py`：检验配置覆盖顺序（含 `False` / `0` 保真）、日志输出规范及 `tempo_sft.robot` 零重型依赖导入隔离；
- `tests/test_data_pipeline.py`：检验多任务 LeRobot v2.1 合并重编号与 `.mjpgbin` 帧时间戳对齐逻辑；
- `tests/test_robot_console.py`：检验真机控制台直接使能流程、Flask 网页接口与路径校验、Mock 策略闭环执行以及 PyAV H.264 视频导出。

---

## 开源协议与第三方声明

本项目主体代码基于 [Apache License 2.0](LICENSE) 发布；Gemma 相关权重与补丁需遵守 [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt)。完整第三方依赖说明见 [THIRD_PARTY.md](THIRD_PARTY.md)。
