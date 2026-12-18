from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_TASKS: dict[str, str] = {
    "0": "Pick up the green rectangular block from the slowly moving blue plate and place it in the green paper cup.",
    "1": "Pick up the green test tube and place it in the slowly moving white basket.",
    "2": "Pick up the paper cup from the wooden table and stack it on top of the other paper cup on the slowly moving blue plate.",
    "3": "Pick up the small red spherical block from the slowly moving blue plate and place it in the red paper cup.",
}

TASK_SHORT_LABELS: dict[int, str] = {
    0: "Green Block -> Green Cup",
    1: "Green Tube -> White Basket",
    2: "Cup -> Cup on Blue Plate",
    3: "Red Sphere -> Red Cup",
}

TASK_SHORT_LABELS_ZH: dict[int, str] = {
    0: "绿方块 → 绿纸杯",
    1: "绿试管 → 白篮子",
    2: "纸杯叠蓝盘纸杯",
    3: "红球 → 红纸杯",
}


@dataclass(frozen=True)
class DataConfig:
    raw_dir: str = "datasets/raw_piper"
    merged_dir: str = "datasets/piper_tempo_all"
    sam2_cache_dir: str = "caches/sam2/piper_tempo_all"
    sam2_repo: str = "third_party/sam2"
    sam2_ckpt: str = "checkpoints/sam2.1_hiera_tiny.pt"
    device: str = "cuda:0"
    workers: int = 8
    skip_video_check: bool = False
    logging_level: str = "INFO"


@dataclass(frozen=True)
class TrainRunConfig:
    config_name: str = "pi05_piper_tempo"
    exp_name: str = "piper_all_7ep"
    checkpoint_base_dir: str = "checkpoints"
    assets_base_dir: str = "configs"
    lerobot_home: str = "datasets"
    data_root: str = "caches"
    sam2_repo: str = "third_party/sam2"
    sam2_ckpt: str = "checkpoints/sam2.1_hiera_tiny.pt"
    epochs: int = 7
    batch_size: int = 32
    grad_accum_steps: int = 4
    num_workers: int = 12
    rolling_save_steps: int = 483
    fused_adamw: bool = True
    skip_masked_cams: bool = True
    grad_checkpoint: bool = False
    resume: bool = False
    nproc_per_node: int = 1
    logging_level: str = "INFO"


@dataclass(frozen=True)
class ServerConfig:
    config_name: str = "pi05_piper_tempo"
    checkpoint: str = "checkpoints/epoch5"
    sam_ckpt: str = "checkpoints/sam2.1_hiera_tiny.pt"
    sam_repo: str = "third_party/sam2"
    host: str = "127.0.0.1"
    port: int = 8000
    policy_device: str = "cuda:0"
    vision_device: str = "cuda:0"
    sam_device: str = "cuda:2"
    sam_encoder_device: str = "cuda:3"
    sam_batch_size: int = 2
    compile_denoiser: bool = True
    sampling_steps: int = 10
    status_dir: str = "outputs/server"
    logging_level: str = "INFO"


@dataclass(frozen=True)
class CameraOptions:
    width: int = 640
    height: int = 480
    fps: int = 30
    fourcc: str = "MJPG"
    buffers: int = 4
    jpeg_quality: int = 85
    exposure_auto_priority: int = 0


@dataclass(frozen=True)
class TeleopOptions:
    control_mode: str = "move_js"
    gripper_effort: int = 1000


@dataclass(frozen=True)
class WebOptions:
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8765


@dataclass(frozen=True)
class RecordingOptions:
    output_dir: str = "outputs/recordings"
    auto_record: bool = True
    crf: int = 18
    threads: int = 2


@dataclass(frozen=True)
class RobotConfig:
    server_url: str = "ws://127.0.0.1:8001"
    can_interface: str = "can-l-student"
    control_hz: float = 30.0
    data_timeout_s: float = 1.0
    opencv_threads: int = 1
    policy_image_max_side: int = 224
    policy_jpeg_quality: int = 85
    cameras: dict[str, str] = field(
        default_factory=lambda: {"head": "/dev/video0", "left_wrist": "/dev/video2"}
    )
    camera: CameraOptions = field(default_factory=CameraOptions)
    teleop: TeleopOptions = field(default_factory=TeleopOptions)
    tasks: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_TASKS))
    prompt: str = DEFAULT_TASKS["0"]
    web: WebOptions = field(default_factory=WebOptions)
    recording: RecordingOptions = field(default_factory=RecordingOptions)
    return_home_deg_s: float = 25.0
    return_home_gripper_m_s: float = 0.04
    logging_level: str = "INFO"

    def to_runtime_dict(self) -> dict[str, Any]:
        return {
            "server_url": self.server_url,
            "can_interface": self.can_interface,
            "control_hz": self.control_hz,
            "data_timeout_s": self.data_timeout_s,
            "opencv_threads": self.opencv_threads,
            "policy_image_max_side": self.policy_image_max_side,
            "policy_jpeg_quality": self.policy_jpeg_quality,
            "cameras": dict(self.cameras),
            "camera": asdict(self.camera),
            "teleop": asdict(self.teleop),
            "tasks": {str(k): str(v) for k, v in self.tasks.items()},
            "prompt": self.prompt,
            "web": asdict(self.web),
            "recording": asdict(self.recording),
            "safety": {
                "return_home_deg_s": self.return_home_deg_s,
                "return_home_gripper_m_s": self.return_home_gripper_m_s,
            },
        }


def find_repo_root(start: Path | None = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    return Path(__file__).resolve().parents[2]


def load_yaml_file(path: Path | None) -> tuple[dict[str, Any], Path | None]:
    if path is None:
        return {}, None
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {resolved}. Pass an existing file via --config."
        )
    loaded = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if loaded is None:
        return {}, resolved
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at top level in {resolved}, got {type(loaded).__name__}")
    return loaded, resolved


def pick_value(cli_val: Any, env_key: str | None, yaml_val: Any, default_val: Any, cast: Any = None) -> Any:
    # 遵循 CLI > ENV > YAML > default，且严格判断 is not None 避免吞掉 False / 0。
    if cli_val is not None:
        raw = cli_val
    elif env_key and os.environ.get(env_key) is not None:
        raw = os.environ[env_key]
    elif yaml_val is not None:
        raw = yaml_val
    else:
        raw = default_val

    if cast is bool and isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean value {raw!r} for {env_key or 'config field'}")
    return cast(raw) if (cast is not None and raw is not None) else raw


def resolve_user_path(raw: str, base_dir: Path | None = None) -> str:
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    root = base_dir if base_dir is not None else Path.cwd()
    return str((root / p).resolve())


def load_data_config(config_path: Path | None = None, cli_overrides: dict[str, Any] | None = None) -> DataConfig:
    data, cfg_file = load_yaml_file(config_path)
    ov = cli_overrides or {}
    base_dir = cfg_file.parent.parent if (cfg_file and cfg_file.parent.name == "configs") else find_repo_root()
    ds = data.get("dataset", {})
    sam = data.get("sam2", {})
    log = data.get("logging", {})
    dflt = DataConfig()

    return DataConfig(
        raw_dir=resolve_user_path(pick_value(ov.get("raw_dir"), None, ds.get("raw_dir"), dflt.raw_dir, str), base_dir),
        merged_dir=resolve_user_path(
            pick_value(ov.get("merged_dir"), None, ds.get("merged_dir"), dflt.merged_dir, str), base_dir
        ),
        sam2_cache_dir=resolve_user_path(
            pick_value(ov.get("sam2_cache_dir"), None, sam.get("cache_dir"), dflt.sam2_cache_dir, str), base_dir
        ),
        sam2_repo=resolve_user_path(
            pick_value(ov.get("sam2_repo"), "SAM2_REPO", sam.get("repo"), dflt.sam2_repo, str), base_dir
        ),
        sam2_ckpt=resolve_user_path(
            pick_value(ov.get("sam2_ckpt"), "SAM2_CKPT", sam.get("checkpoint"), dflt.sam2_ckpt, str), base_dir
        ),
        device=pick_value(ov.get("device"), None, sam.get("device"), dflt.device, str),
        workers=pick_value(ov.get("workers"), None, ds.get("workers"), dflt.workers, int),
        skip_video_check=pick_value(
            ov.get("skip_video_check"), None, ds.get("skip_video_check"), dflt.skip_video_check, bool
        ),
        logging_level=pick_value(ov.get("logging_level"), "TEMPO_LOG_LEVEL", log.get("level"), dflt.logging_level, str),
    )


def load_train_config(config_path: Path | None = None, cli_overrides: dict[str, Any] | None = None) -> TrainRunConfig:
    data, cfg_file = load_yaml_file(config_path)
    ov = cli_overrides or {}
    base_dir = cfg_file.parent.parent if (cfg_file and cfg_file.parent.name == "configs") else find_repo_root()
    exp = data.get("experiment", {})
    paths = data.get("paths", {})
    sched = data.get("training", {})
    log = data.get("logging", {})
    dflt = TrainRunConfig()

    return TrainRunConfig(
        config_name=pick_value(ov.get("config_name"), None, exp.get("config_name"), dflt.config_name, str),
        exp_name=pick_value(ov.get("exp_name"), "EXP", exp.get("exp_name"), dflt.exp_name, str),
        checkpoint_base_dir=resolve_user_path(
            pick_value(ov.get("checkpoint_base_dir"), None, paths.get("checkpoint_base_dir"), dflt.checkpoint_base_dir, str),
            base_dir,
        ),
        assets_base_dir=resolve_user_path(
            pick_value(ov.get("assets_base_dir"), None, paths.get("assets_base_dir"), dflt.assets_base_dir, str),
            base_dir,
        ),
        lerobot_home=resolve_user_path(
            pick_value(ov.get("lerobot_home"), "HF_LEROBOT_HOME", paths.get("lerobot_home"), dflt.lerobot_home, str),
            base_dir,
        ),
        data_root=resolve_user_path(
            pick_value(ov.get("data_root"), "TEMPO_DATA_ROOT", paths.get("data_root"), dflt.data_root, str),
            base_dir,
        ),
        sam2_repo=resolve_user_path(
            pick_value(ov.get("sam2_repo"), "SAM2_REPO", paths.get("sam2_repo"), dflt.sam2_repo, str),
            base_dir,
        ),
        sam2_ckpt=resolve_user_path(
            pick_value(ov.get("sam2_ckpt"), "SAM2_CKPT", paths.get("sam2_ckpt"), dflt.sam2_ckpt, str),
            base_dir,
        ),
        epochs=pick_value(ov.get("epochs"), "TEMPO_EPOCHS", sched.get("epochs"), dflt.epochs, int),
        batch_size=pick_value(ov.get("batch_size"), None, sched.get("batch_size"), dflt.batch_size, int),
        grad_accum_steps=pick_value(
            ov.get("grad_accum_steps"), None, sched.get("grad_accum_steps"), dflt.grad_accum_steps, int
        ),
        num_workers=pick_value(ov.get("num_workers"), None, sched.get("num_workers"), dflt.num_workers, int),
        rolling_save_steps=pick_value(
            ov.get("rolling_save_steps"),
            "TEMPO_ROLLING_SAVE_STEPS",
            sched.get("rolling_save_steps"),
            dflt.rolling_save_steps,
            int,
        ),
        fused_adamw=pick_value(ov.get("fused_adamw"), "TEMPO_FUSED_ADAMW", sched.get("fused_adamw"), dflt.fused_adamw, bool),
        skip_masked_cams=pick_value(
            ov.get("skip_masked_cams"), "TEMPO_SKIP_MASKED_CAMS", sched.get("skip_masked_cams"), dflt.skip_masked_cams, bool
        ),
        grad_checkpoint=pick_value(
            ov.get("grad_checkpoint"), "TEMPO_GRAD_CKPT", sched.get("grad_checkpoint"), dflt.grad_checkpoint, bool
        ),
        resume=pick_value(ov.get("resume"), None, sched.get("resume"), dflt.resume, bool),
        nproc_per_node=pick_value(ov.get("nproc_per_node"), None, sched.get("nproc_per_node"), dflt.nproc_per_node, int),
        logging_level=pick_value(ov.get("logging_level"), "TEMPO_LOG_LEVEL", log.get("level"), dflt.logging_level, str),
    )


def load_server_config(config_path: Path | None = None, cli_overrides: dict[str, Any] | None = None) -> ServerConfig:
    data, cfg_file = load_yaml_file(config_path)
    ov = cli_overrides or {}
    base_dir = cfg_file.parent.parent if (cfg_file and cfg_file.parent.name == "configs") else find_repo_root()
    mdl = data.get("model", {})
    net = data.get("network", {})
    dev = data.get("devices", {})
    inf = data.get("inference", {})
    out = data.get("output", {})
    log = data.get("logging", {})
    dflt = ServerConfig()

    return ServerConfig(
        config_name=pick_value(ov.get("config_name"), None, mdl.get("config_name"), dflt.config_name, str),
        checkpoint=resolve_user_path(
            pick_value(ov.get("checkpoint"), "TEMPO_CHECKPOINT", mdl.get("checkpoint"), dflt.checkpoint, str),
            base_dir,
        ),
        sam_ckpt=resolve_user_path(
            pick_value(ov.get("sam_ckpt"), "SAM2_CKPT", mdl.get("sam_ckpt"), dflt.sam_ckpt, str),
            base_dir,
        ),
        sam_repo=resolve_user_path(
            pick_value(ov.get("sam_repo"), "SAM2_REPO", mdl.get("sam_repo"), dflt.sam_repo, str),
            base_dir,
        ),
        host=pick_value(ov.get("host"), None, net.get("host"), dflt.host, str),
        port=pick_value(ov.get("port"), None, net.get("port"), dflt.port, int),
        policy_device=pick_value(ov.get("policy_device"), None, dev.get("policy"), dflt.policy_device, str),
        vision_device=pick_value(ov.get("vision_device"), None, dev.get("vision"), dflt.vision_device, str),
        sam_device=pick_value(ov.get("sam_device"), None, dev.get("sam_memory"), dflt.sam_device, str),
        sam_encoder_device=pick_value(
            ov.get("sam_encoder_device"), None, dev.get("sam_encoder"), dflt.sam_encoder_device, str
        ),
        sam_batch_size=pick_value(ov.get("sam_batch_size"), None, inf.get("sam_batch_size"), dflt.sam_batch_size, int),
        compile_denoiser=pick_value(
            ov.get("compile_denoiser"), None, inf.get("compile_denoiser"), dflt.compile_denoiser, bool
        ),
        sampling_steps=pick_value(ov.get("sampling_steps"), None, inf.get("sampling_steps"), dflt.sampling_steps, int),
        status_dir=resolve_user_path(
            pick_value(ov.get("status_dir"), None, out.get("status_dir"), dflt.status_dir, str),
            base_dir,
        ),
        logging_level=pick_value(ov.get("logging_level"), "TEMPO_LOG_LEVEL", log.get("level"), dflt.logging_level, str),
    )


def load_robot_config(config_path: Path | None = None, cli_overrides: dict[str, Any] | None = None) -> RobotConfig:
    data, cfg_file = load_yaml_file(config_path)
    ov = cli_overrides or {}
    base_dir = cfg_file.parent.parent if (cfg_file and cfg_file.parent.name == "configs") else find_repo_root()
    ep = data.get("endpoint", {})
    rob = data.get("robot", {})
    cam_nodes = data.get("cameras", {})
    cam_opts = data.get("camera_stream", {})
    pol = data.get("policy", {})
    teleop = data.get("teleop", {})
    web = data.get("web", {})
    rec = data.get("recording", {})
    tasks_raw = data.get("tasks", {})
    log = data.get("logging", {})
    dflt = RobotConfig()

    merged_tasks = {str(k): str(v) for k, v in (tasks_raw or DEFAULT_TASKS).items()}
    cameras = {
        "head": pick_value(ov.get("head_camera"), None, cam_nodes.get("head"), dflt.cameras["head"], str),
        "left_wrist": pick_value(
            ov.get("wrist_camera"), None, cam_nodes.get("left_wrist"), dflt.cameras["left_wrist"], str
        ),
    }

    cam_cfg = CameraOptions(
        width=pick_value(None, None, cam_opts.get("width"), dflt.camera.width, int),
        height=pick_value(None, None, cam_opts.get("height"), dflt.camera.height, int),
        fps=pick_value(None, None, cam_opts.get("fps"), dflt.camera.fps, int),
        fourcc=pick_value(None, None, cam_opts.get("fourcc"), dflt.camera.fourcc, str),
        buffers=pick_value(None, None, cam_opts.get("buffers"), dflt.camera.buffers, int),
        jpeg_quality=pick_value(None, None, cam_opts.get("jpeg_quality"), dflt.camera.jpeg_quality, int),
        exposure_auto_priority=pick_value(
            None, None, cam_opts.get("exposure_auto_priority"), dflt.camera.exposure_auto_priority, int
        ),
    )
    teleop_cfg = TeleopOptions(
        control_mode=pick_value(None, None, teleop.get("control_mode"), dflt.teleop.control_mode, str),
        gripper_effort=pick_value(None, None, teleop.get("gripper_effort"), dflt.teleop.gripper_effort, int),
    )
    web_cfg = WebOptions(
        enabled=pick_value(ov.get("web_enabled"), None, web.get("enabled"), dflt.web.enabled, bool),
        host=pick_value(ov.get("web_host"), None, web.get("host"), dflt.web.host, str),
        port=pick_value(ov.get("web_port"), None, web.get("port"), dflt.web.port, int),
    )
    rec_dir = resolve_user_path(
        pick_value(ov.get("record_dir"), None, rec.get("output_dir"), dflt.recording.output_dir, str),
        base_dir,
    )
    rec_cfg = RecordingOptions(
        output_dir=rec_dir,
        auto_record=pick_value(ov.get("auto_record"), None, rec.get("auto_record"), dflt.recording.auto_record, bool),
        crf=pick_value(ov.get("export_crf"), None, rec.get("crf"), dflt.recording.crf, int),
        threads=pick_value(ov.get("export_threads"), None, rec.get("threads"), dflt.recording.threads, int),
    )

    return RobotConfig(
        server_url=pick_value(ov.get("server_url"), "TEMPO_SERVER_URL", ep.get("server_url"), dflt.server_url, str),
        can_interface=pick_value(ov.get("can_interface"), None, rob.get("can_interface"), dflt.can_interface, str),
        control_hz=pick_value(ov.get("control_hz"), None, rob.get("control_hz"), dflt.control_hz, float),
        data_timeout_s=pick_value(None, None, rob.get("data_timeout_s"), dflt.data_timeout_s, float),
        opencv_threads=pick_value(None, None, rob.get("opencv_threads"), dflt.opencv_threads, int),
        policy_image_max_side=pick_value(None, None, pol.get("image_max_side"), dflt.policy_image_max_side, int),
        policy_jpeg_quality=pick_value(None, None, pol.get("jpeg_quality"), dflt.policy_jpeg_quality, int),
        cameras=cameras,
        camera=cam_cfg,
        teleop=teleop_cfg,
        tasks=merged_tasks,
        prompt=str(ov.get("prompt") or merged_tasks.get("0") or dflt.prompt),
        web=web_cfg,
        recording=rec_cfg,
        return_home_deg_s=pick_value(None, None, rob.get("return_home_deg_s"), dflt.return_home_deg_s, float),
        return_home_gripper_m_s=pick_value(
            None, None, rob.get("return_home_gripper_m_s"), dflt.return_home_gripper_m_s, float
        ),
        logging_level=pick_value(ov.get("logging_level"), "TEMPO_LOG_LEVEL", log.get("level"), dflt.logging_level, str),
    )
