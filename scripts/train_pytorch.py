"""
PyTorch training entrypoint for PI0/PI05 with multi-GPU and multi-node (DDP) support.
This script mirrors the behavior of the JAX trainer (`scripts/train.py`) but runs
entirely in PyTorch using the `PI0Pytorch` model and your existing config/data
pipeline from `src/openpi/training/config.py` and `src/openpi/training/data_loader.py`.

Usage
Single GPU:
  python scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>
  Example:
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test --resume  # Resume from latest checkpoint
Multi-GPU (single node):
  torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>
  Example:
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume
Multi-Node Training:
	torchrun \
    --nnodes=<num_nodes> --nproc_per_node=<gpus_per_node> --node_rank=<rank_of_node> \
    --master_addr=<master_ip> --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>

"""

import dataclasses
import gc
import logging
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import threading
import time

import jax
import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.parallel
import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import wandb

import openpi.models.pi0_config
import openpi.models_pytorch.pi0_pytorch
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data


_RESET = "\x1b[0m"
_DIM = "\x1b[2m"
_BOLD = "\x1b[1m"
# Level tag colours: DEBUG cyan, INFO green, WARNING yellow, ERROR red, CRITICAL white-on-red.
_LEVEL_COLORS = {"D": "\x1b[36m", "I": "\x1b[32m", "W": "\x1b[33m", "E": "\x1b[31m", "C": "\x1b[97;41m"}


def _message_color(msg: str) -> str:
    """Colour INFO lines by meaning so the stream is easy to scan: steps, checkpoints, GPU, data, config."""
    if msg.startswith("step="):
        return "\x1b[96m"  # bright cyan: training progress
    if "heckpoint" in msg or msg.startswith("Saved") or "[sync]" in msg:
        return "\x1b[95;1m"  # bold magenta: checkpoints / Drive sync
    if "GPU" in msg or "memory" in msg:
        return "\x1b[94m"  # bright blue: GPU / memory
    if msg.startswith("[epoch") or "Epoch" in msg or "epoch" in msg:
        return "\x1b[93;1m"  # bold yellow: epoch boundaries
    if "LR schedule" in msg or "Training config" in msg or "Optimizer" in msg or "precision" in msg:
        return "\x1b[92m"  # bright green: configuration
    return ""


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}
    use_color = os.environ.get("FORCE_COLOR") == "1" or sys.stderr.isatty()

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            level = level_mapping.get(record.levelname, record.levelname)
            ts = f"{self.formatTime(record, '%H:%M:%S')}.{int(record.msecs):03d}"
            msg = record.getMessage()
            tail = f"({record.process}:{record.filename}:{record.lineno})"
            if use_color:
                lvl_c = _LEVEL_COLORS.get(level, "")
                msg_c = _message_color(msg) if level == "I" else lvl_c
                line = f"{_DIM}{ts}{_RESET} {lvl_c}{_BOLD}[{level}]{_RESET} {msg_c}{msg}{_RESET} {_DIM}{tail}{_RESET}"
            else:
                line = f"{ts} [{level}] {msg:<80} {tail}"
            if record.exc_info:
                line += "\n" + self.formatException(record.exc_info)
            return line

    formatter = CustomFormatter()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, enabled: bool = True):
    """Initialize wandb logging."""
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")

    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")

        # Set up debugging environment variables for DDP issues
        if os.environ.get("TORCH_DISTRIBUTED_DEBUG") is None:
            os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def set_seed(seed: int, local_rank: int):
    torch.manual_seed(seed + local_rank)
    np.random.seed(seed + local_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + local_rank)


def build_datasets(config: _config.TrainConfig):
    # Use the unified data loader with PyTorch framework
    data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=True)
    return data_loader, data_loader.data_config()


def get_model_state_dict(model):
    """Get state dict from model, handling DDP wrapper."""
    return (
        model.module.state_dict()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.state_dict()
    )


def get_model_parameters(model):
    """Get parameters from model, handling DDP wrapper."""
    return (
        model.module.parameters()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.parameters()
    )


def gpu_stats() -> str:
    """One-line GPU utilisation / memory summary from nvidia-smi (empty string if unavailable)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()[0]
        util, used, total, power = [x.strip() for x in out.split(",")]
        return f"gpu_util={util}% gpu_mem={float(used) / 1024:.1f}/{float(total) / 1024:.1f}GiB power={float(power):.0f}W"
    except Exception:  # noqa: BLE001
        return ""


_SYNC_LOCK = threading.Lock()
_ACTIVE_SYNC_THREADS: list[threading.Thread] = []


def _wait_for_sync() -> None:
    """Wait for any in-flight background checkpoint syncs to finish."""
    for t in list(_ACTIVE_SYNC_THREADS):
        if t.is_alive():
            t.join()
    _ACTIVE_SYNC_THREADS.clear()


def _sync_checkpoint_to_dir(ckpt_dir: pathlib.Path, sync_root: pathlib.Path, is_rolling: bool = False) -> None:
    """Copy a finished checkpoint atomically into a persistent dir, e.g. Google Drive, and prune old optimizer states."""
    t0 = time.time()
    dst = sync_root / ckpt_dir.name
    tmp_dst = sync_root / f"tmp_{ckpt_dir.name}"
    prev_dst = sync_root / f"prev_{ckpt_dir.name}"
    try:
        with _SYNC_LOCK:
            if not ckpt_dir.exists():
                logging.warning(f"[sync] skipped missing source {ckpt_dir}")
                return
            if tmp_dst.exists():
                shutil.rmtree(tmp_dst, ignore_errors=True)
            tmp_dst.mkdir(parents=True, exist_ok=True)
            for item in sorted(ckpt_dir.rglob("*")):
                rel = item.relative_to(ckpt_dir)
                target = tmp_dst / rel
                if item.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, target)
            if prev_dst.exists():
                shutil.rmtree(prev_dst, ignore_errors=True)
            if dst.exists():
                dst.rename(prev_dst)
            tmp_dst.rename(dst)
            if prev_dst.exists():
                shutil.rmtree(prev_dst, ignore_errors=True)
            # Keep only the newest optimizer state in the persistent copy as well.
            for other in sync_root.iterdir():
                if other.is_dir() and other.name.isdigit() and other != dst and (other / "optimizer.pt").exists():
                    (other / "optimizer.pt").unlink()
            if not is_rolling:
                rolling_dst = sync_root / "latest_resume"
                if rolling_dst.exists():
                    shutil.rmtree(rolling_dst, ignore_errors=True)
            size_gb = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1e9
            logging.info(f"[sync] checkpoint {ckpt_dir.name} -> {dst} ({size_gb:.1f} GB, {time.time() - t0:.0f}s)")
    except Exception as e:  # noqa: BLE001
        shutil.rmtree(tmp_dst, ignore_errors=True)
        logging.warning(f"[sync] FAILED to copy {ckpt_dir} -> {dst}: {e!r} (training continues)")


def _post_save(config, final_ckpt_dir: pathlib.Path, is_rolling: bool = False) -> None:
    sync_dir = os.environ.get("TEMPO_SYNC_DIR")
    if sync_dir:
        _ACTIVE_SYNC_THREADS[:] = [t for t in _ACTIVE_SYNC_THREADS if t.is_alive()]
        t = threading.Thread(
            target=_sync_checkpoint_to_dir,
            args=(final_ckpt_dir, pathlib.Path(sync_dir), is_rolling),
            daemon=False,
        )
        _ACTIVE_SYNC_THREADS.append(t)
        t.start()


def _is_complete_checkpoint_dir(ckpt_dir: pathlib.Path) -> bool:
    return (
        ckpt_dir.is_dir()
        and (ckpt_dir / "model.safetensors").is_file()
        and (ckpt_dir / "optimizer.pt").is_file()
        and (ckpt_dir / "metadata.pt").is_file()
    )


def _find_latest_resumable_checkpoint(checkpoint_dir: pathlib.Path) -> tuple[int, pathlib.Path] | None:
    """Return (global_step, ckpt_dir) for the newest complete checkpoint (numeric epoch dir or rolling slot)."""
    if not checkpoint_dir.exists():
        return None
    candidates: list[tuple[int, pathlib.Path]] = []
    for d in checkpoint_dir.iterdir():
        if d.is_dir() and d.name.isdigit() and _is_complete_checkpoint_dir(d):
            candidates.append((int(d.name), d))
    for slot_name in ("latest_resume", "prev_latest_resume"):
        slot_dir = checkpoint_dir / slot_name
        if _is_complete_checkpoint_dir(slot_dir):
            try:
                meta = torch.load(slot_dir / "metadata.pt", map_location="cpu", weights_only=False)
                step = int(meta["global_step"])
                candidates.append((step, slot_dir))
                break
            except Exception as e:  # noqa: BLE001
                logging.warning(f"Ignoring unreadable rolling checkpoint {slot_dir}: {e!r}")
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])


def save_checkpoint(model, optimizer, global_step, config, is_main, data_config):
    """Save a checkpoint (permanent epoch checkpoint or rolling mid-epoch resume snapshot)."""
    if not is_main:
        return

    is_epoch_save = (global_step % config.save_interval == 0 and global_step > 0) or global_step == config.num_train_steps
    rolling_every = int(os.environ.get("TEMPO_ROLLING_SAVE_STEPS", "0"))
    dist_to_epoch = (config.save_interval - (global_step % config.save_interval)) if config.save_interval > 0 else rolling_every
    is_rolling_save = (
        (not is_epoch_save)
        and rolling_every > 0
        and global_step > 0
        and (global_step % rolling_every == 0)
        and dist_to_epoch >= min(100, max(1, rolling_every // 2))
    )
    if not (is_epoch_save or is_rolling_save):
        return

    target_name = f"{global_step}" if is_epoch_save else "latest_resume"
    final_ckpt_dir = config.checkpoint_dir / target_name
    tmp_ckpt_dir = config.checkpoint_dir / f"tmp_{target_name}"

    if tmp_ckpt_dir.exists():
        shutil.rmtree(tmp_ckpt_dir)
    tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save model state using safetensors (handle shared tensors)
    model_to_save = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    safetensors.torch.save_model(model_to_save, tmp_ckpt_dir / "model.safetensors")

    # Save optimizer state using PyTorch format
    torch.save(optimizer.state_dict(), tmp_ckpt_dir / "optimizer.pt")

    # Save training metadata (avoid saving full config to prevent JAX/Flax compatibility issues)
    metadata = {
        "global_step": global_step,
        "config": dataclasses.asdict(config),
        "timestamp": time.time(),
        "is_rolling": is_rolling_save,
    }
    torch.save(metadata, tmp_ckpt_dir / "metadata.pt")

    # save norm stats
    norm_stats = data_config.norm_stats
    if norm_stats is not None and data_config.asset_id is not None:
        _normalize.save(tmp_ckpt_dir / "assets" / data_config.asset_id, norm_stats)

    # Atomically swap temp directory into final location and prune stale optimizer states under lock
    with _SYNC_LOCK:
        if final_ckpt_dir.exists():
            shutil.rmtree(final_ckpt_dir)
        tmp_ckpt_dir.rename(final_ckpt_dir)
        if is_epoch_save:
            rolling_local = config.checkpoint_dir / "latest_resume"
            if rolling_local.exists():
                shutil.rmtree(rolling_local)
        if os.environ.get("TEMPO_KEEP_OPT_LATEST_ONLY", "1") == "1":
            for d in config.checkpoint_dir.iterdir():
                if d.is_dir() and d.name.isdigit() and d != final_ckpt_dir and (d / "optimizer.pt").exists():
                    (d / "optimizer.pt").unlink()
                    logging.info(f"Checkpoint housekeeping: removed old optimizer state of step {d.name} (weights kept)")

    kind = "rolling resume checkpoint" if is_rolling_save else "checkpoint"
    logging.info(f"Saved {kind} at step {global_step} -> {final_ckpt_dir}")
    _post_save(config, final_ckpt_dir, is_rolling=is_rolling_save)

    # Log checkpoint to wandb
    if config.wandb_enabled:
        wandb.log({"checkpoint_step": global_step}, step=global_step)


def load_checkpoint(model, optimizer, checkpoint_dir, device):
    """Load the latest checkpoint and return the global step."""
    found = _find_latest_resumable_checkpoint(checkpoint_dir)
    if found is None:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    latest_step, ckpt_dir = found
    logging.info(f"Loading resumable checkpoint at step {latest_step} from {ckpt_dir}")

    # Clear memory before loading checkpoints
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "before_loading_checkpoint")

    try:
        # Load model state with error handling
        logging.info("Loading model state...")
        safetensors_path = ckpt_dir / "model.safetensors"

        if safetensors_path.exists():
            model_to_load = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
            safetensors.torch.load_model(model_to_load, safetensors_path, device=str(device))
            logging.info("Loaded model state from safetensors format")
        else:
            raise FileNotFoundError(f"No model checkpoint found at {ckpt_dir}")

        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_model")

        # Load optimizer state with error handling
        logging.info("Loading optimizer state...")
        optimizer_path = ckpt_dir / "optimizer.pt"

        if optimizer_path.exists():
            optimizer_state_dict = torch.load(optimizer_path, map_location=device, weights_only=False)
            logging.info("Loaded optimizer state from pt format")
        else:
            raise FileNotFoundError(f"No optimizer checkpoint found at {ckpt_dir}")

        optimizer.load_state_dict(optimizer_state_dict)
        del optimizer_state_dict
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_optimizer")

        # Load metadata
        logging.info("Loading metadata...")
        metadata = torch.load(ckpt_dir / "metadata.pt", map_location=device, weights_only=False)
        global_step = metadata.get("global_step", latest_step)
        del metadata
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_metadata")

        logging.info(f"Successfully loaded all checkpoint components from step {latest_step}")
        return global_step

    except RuntimeError as e:
        if "out of memory" in str(e):
            # Clear memory and provide detailed error message
            torch.cuda.empty_cache()
            gc.collect()
            logging.error(f"Out of memory error while loading checkpoint: {e!s}")
            log_memory_usage(device, latest_step, "after_oom_error")
            raise RuntimeError(
                "Out of memory while loading checkpoint. Try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
            ) from e
        raise


def get_latest_checkpoint_step(checkpoint_dir):
    """Get the latest checkpoint step number from a checkpoint directory."""
    found = _find_latest_resumable_checkpoint(checkpoint_dir)
    return found[0] if found is not None else None


def log_memory_usage(device, step, phase="unknown"):
    """Log detailed memory usage information."""
    if not torch.cuda.is_available():
        return

    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    memory_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    memory_free = memory_free / 1e9

    # Get more detailed memory info
    memory_stats = torch.cuda.memory_stats(device)
    max_memory_allocated = memory_stats.get("allocated_bytes.all.peak", 0) / 1e9
    max_memory_reserved = memory_stats.get("reserved_bytes.all.peak", 0) / 1e9

    # Get DDP info if available
    ddp_info = ""
    if dist.is_initialized():
        ddp_info = f" | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}"

    logging.info(
        f"Step {step} ({phase}): GPU memory - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, free: {memory_free:.2f}GB, peak_allocated: {max_memory_allocated:.2f}GB, peak_reserved: {max_memory_reserved:.2f}GB{ddp_info}"
    )


def train_loop(config: _config.TrainConfig):
    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or (dist.get_rank() == 0)
    set_seed(config.seed, local_rank)

    # Initialize checkpoint directory and wandb
    resuming = False
    if config.resume:
        # Find checkpoint directory based on experiment name
        exp_checkpoint_dir = config.checkpoint_dir
        if exp_checkpoint_dir.exists():
            # Use validation to find the latest working checkpoint
            latest_step = get_latest_checkpoint_step(exp_checkpoint_dir)
            if latest_step is not None:
                resuming = True
                logging.info(
                    f"Resuming from experiment checkpoint directory: {exp_checkpoint_dir} at step {latest_step}"
                )
            else:
                raise FileNotFoundError(f"No valid checkpoints found in {exp_checkpoint_dir} for resume")
        else:
            raise FileNotFoundError(f"Experiment checkpoint directory {exp_checkpoint_dir} does not exist for resume")
    elif config.overwrite and config.checkpoint_dir.exists():
        shutil.rmtree(config.checkpoint_dir)
        logging.info(f"Overwriting checkpoint directory: {config.checkpoint_dir}")

    # Create checkpoint directory with experiment name
    if not resuming:
        # For new runs, create experiment-specific checkpoint directory
        exp_checkpoint_dir = config.checkpoint_dir
        exp_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Created experiment checkpoint directory: {exp_checkpoint_dir}")
    else:
        # For resume, checkpoint_dir is already set to the experiment directory
        logging.info(f"Using existing experiment checkpoint directory: {config.checkpoint_dir}")

    # Initialize wandb (only on main process)
    if is_main:
        init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    # Build data loader using the unified data loader
    # Calculate effective batch size per GPU for DDP
    # For N GPUs, each GPU should get batch_size/N samples, so total across all GPUs is batch_size
    world_size = torch.distributed.get_world_size() if use_ddp else 1
    effective_batch_size = config.batch_size // world_size
    logging.info(
        f"Using batch size per GPU: {effective_batch_size} (total batch size across {world_size} GPUs: {config.batch_size})"
    )

    # Pass the original batch size to data loader - it will handle DDP splitting internally
    loader, data_config = build_datasets(config)

    # Epoch-based schedule: TEMPO_EPOCHS=N trains exactly N full passes over the dataset and saves one checkpoint
    # at the end of every epoch (step counts, save_interval and the cosine-decay horizon are all derived from the
    # real number of batches per epoch, so they cannot drift from the data).
    # One optimizer step consumes `grad_accum_steps` loader batches (effective batch = batch_size * grad_accum_steps),
    # so an epoch is len(loader) // grad_accum_steps optimizer steps.
    steps_per_epoch = max(1, len(loader) // max(1, config.grad_accum_steps))
    if os.environ.get("TEMPO_EPOCHS"):
        n_epochs = int(os.environ["TEMPO_EPOCHS"])
        total_steps = steps_per_epoch * n_epochs
        config = dataclasses.replace(
            config,
            num_train_steps=total_steps,
            save_interval=steps_per_epoch,
            keep_period=steps_per_epoch,
            lr_schedule=dataclasses.replace(config.lr_schedule, decay_steps=total_steps),
        )
        logging.info(
            f"Epoch schedule: {n_epochs} epochs x {steps_per_epoch} steps/epoch = {total_steps} steps, "
            f"checkpoint every {steps_per_epoch} steps (end of each epoch)"
        )
    num_epochs_total = max(1, config.num_train_steps / steps_per_epoch)

    # Log sample images to wandb on first batch
    if is_main and config.wandb_enabled and not resuming:
        # Create a separate data loader for sample batch to avoid consuming the main loader
        sample_data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=False)
        sample_batch = next(iter(sample_data_loader))
        # Convert observation and actions to torch tensors (handle 2 or 3-tuple)
        observation, actions = sample_batch[0], sample_batch[1]
        sample_batch = observation.to_dict()
        sample_batch["actions"] = actions

        # Create sample images for wandb
        images_to_log = []
        # Get batch size from the first image tensor
        batch_size = next(iter(sample_batch["image"].values())).shape[0]
        for i in range(min(5, batch_size)):
            # Concatenate all camera views horizontally for this batch item
            # Convert from NCHW to NHWC format for wandb. TEMPO-MOT: images may carry a temporal frame
            # axis (K, C, H, W) -> log the current (last) frame.
            views = []
            for img in sample_batch["image"].values():
                frame = img[i]
                if frame.ndim == 4:
                    frame = frame[-1]
                views.append(frame.permute(1, 2, 0))
            img_concatenated = torch.cat(views, axis=1)
            img_concatenated = img_concatenated.cpu().numpy()
            images_to_log.append(wandb.Image(img_concatenated))

        wandb.log({"camera_views": images_to_log}, step=0)

        # Clear sample batch from memory aggressively
        del sample_batch, observation, actions, images_to_log, img_concatenated
        del sample_data_loader  # Also delete the sample data loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logging.info("Cleared sample batch and data loader from memory")

    # Build model
    if not isinstance(config.model, openpi.models.pi0_config.Pi0Config):
        # Convert dataclass to Pi0Config if needed
        model_cfg = openpi.models.pi0_config.Pi0Config(
            dtype=config.pytorch_training_precision,
            action_dim=config.model.action_dim,
            action_horizon=config.model.action_horizon,
            max_token_len=config.model.max_token_len,
            paligemma_variant=getattr(config.model, "paligemma_variant", "gemma_2b"),
            action_expert_variant=getattr(config.model, "action_expert_variant", "gemma_300m"),
            pi05=getattr(config.model, "pi05", False),
        )
    else:
        model_cfg = config.model
        # Update dtype to match pytorch_training_precision
        object.__setattr__(model_cfg, "dtype", config.pytorch_training_precision)

    model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_cfg).to(device)

    if hasattr(model, "gradient_checkpointing_enable") and os.environ.get("TEMPO_GRAD_CKPT", "1") == "1":
        enable_gradient_checkpointing = True
        model.gradient_checkpointing_enable()
        logging.info("Enabled gradient checkpointing for memory optimization")
    else:
        enable_gradient_checkpointing = False
        logging.info("Gradient checkpointing is disabled (TEMPO_GRAD_CKPT=0 or not supported for this model)")

    # Log initial memory usage after model creation
    if is_main and torch.cuda.is_available():
        log_memory_usage(device, 0, "after_model_creation")

    # Enable TF32 + cuDNN autotuning for all CUDA runs; keep multi-node allocator flags on 8+ GPUs
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if world_size >= 8:
        # Set memory allocation configuration
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
        logging.info("Enabled memory optimizations for 8+ GPU training")

    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,  # Disable for memory efficiency
            gradient_as_bucket_view=True,  # Enable for memory efficiency
            static_graph=world_size >= 8,  # Enable for 8+ GPUs
        )

    # Load weights from weight_loader if specified (skip on --resume since checkpoint overwrites all weights)
    if config.pytorch_weight_path is not None and not resuming:
        logging.info(f"Loading weights from: {config.pytorch_weight_path}")

        model_path = os.path.join(config.pytorch_weight_path, "model.safetensors")
        model_to_load = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        state_dict = safetensors.torch.load_file(model_path)

        # Drop tensors whose shape no longer matches the model. This is what lets the u_t head
        # be swapped: action_in_proj / action_out_proj are sized by flow_dim, so warm-starting a
        # predict_ut model from an action-chunk checkpoint (or the reverse) changes their shape.
        # Everything else -- backbone, TEMPO-MOT, TEMPO-ACT -- still transfers.
        own = model_to_load.state_dict()
        resized = [k for k, v in state_dict.items() if k in own and own[k].shape != v.shape]
        for k in resized:
            del state_dict[k]
        if resized:
            logging.info(f"Re-initialized (shape changed vs. checkpoint): {resized}")

        missing, unexpected = model_to_load.load_state_dict(state_dict, strict=False)
        # Modules that are legitimately new on top of the warm-start checkpoint: the TEMPO-MOT
        # SAM2 fusion block, the TEMPO-ACT projections, and the resized flow projections above.
        expected_new = ("sam2_fusion.", "action_history_", "action_in_proj.", "action_out_proj.")
        # Tied weights are reported missing even though they were loaded: PaliGemma ties the token
        # embedding to lm_head, and openpi checkpoints only store the lm_head copy. Detect them by
        # shared storage rather than by name, so any tying scheme is handled.
        loaded_ptrs = {t.data_ptr() for n, t in model_to_load.state_dict().items() if n in state_dict}
        own = model_to_load.state_dict()
        unexpected_missing = [
            k
            for k in missing
            if not k.startswith(expected_new) and own[k].data_ptr() not in loaded_ptrs
        ]
        if missing:
            logging.info(f"Missing keys (initialized fresh): {sorted(missing)}")
        if unexpected_missing:
            raise ValueError(
                f"Checkpoint {model_path} is missing weights the model needs: {sorted(unexpected_missing)}"
            )
        if unexpected:
            logging.warning(f"Unexpected keys in checkpoint (ignored): {sorted(unexpected)}")
        logging.info(f"Loaded PyTorch weights from {config.pytorch_weight_path}")

    # Optimizer + learning rate schedule from config
    warmup_steps = config.lr_schedule.warmup_steps
    peak_lr = config.lr_schedule.peak_lr
    decay_steps = config.lr_schedule.decay_steps
    end_lr = config.lr_schedule.decay_lr

    # Create optimizer with config parameters (use fused CUDA AdamW when available for speed)
    use_fused_adamw = torch.cuda.is_available() and os.environ.get("TEMPO_FUSED_ADAMW", "1") == "1"
    try:
        optim = torch.optim.AdamW(
            model.parameters(),
            lr=peak_lr,
            betas=(config.optimizer.b1, config.optimizer.b2),
            eps=config.optimizer.eps,
            weight_decay=config.optimizer.weight_decay,
            fused=use_fused_adamw,
        )
        if is_main and use_fused_adamw:
            logging.info("Enabled fused CUDA AdamW optimizer")
    except RuntimeError as e:
        logging.warning(f"Fused AdamW unavailable ({e!r}); falling back to standard AdamW")
        optim = torch.optim.AdamW(
            model.parameters(),
            lr=peak_lr,
            betas=(config.optimizer.b1, config.optimizer.b2),
            eps=config.optimizer.eps,
            weight_decay=config.optimizer.weight_decay,
        )

    # Load checkpoint if resuming
    global_step = 0
    if resuming:
        global_step = load_checkpoint(model, optim, config.checkpoint_dir, device)
        logging.info(f"Resumed training from step {global_step}")

    def lr_schedule(step: int):
        if step < warmup_steps:
            # Match JAX behavior: start from peak_lr / (warmup_steps + 1)
            init_lr = peak_lr / (warmup_steps + 1)
            return init_lr + (peak_lr - init_lr) * step / warmup_steps
        # cosine decay
        progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return end_lr + (peak_lr - end_lr) * cos

    model.train()
    start_time = time.time()
    infos = []  # Collect stats over log interval
    if is_main:
        logging.info(
            f"Running on: {platform.node()} | world_size={torch.distributed.get_world_size() if use_ddp else 1}"
        )
        logging.info(
            f"Training config: batch_size={config.batch_size}, effective_batch_size={effective_batch_size}, grad_accum_steps={config.grad_accum_steps}, num_train_steps={config.num_train_steps}"
        )
        logging.info(f"Memory optimizations: gradient_checkpointing={enable_gradient_checkpointing}")
        logging.info(
            f"LR schedule: warmup={warmup_steps}, peak_lr={peak_lr:.2e}, decay_steps={decay_steps}, end_lr={end_lr:.2e}"
        )
        logging.info(
            f"Optimizer: {type(config.optimizer).__name__}, weight_decay={config.optimizer.weight_decay}, clip_norm={config.optimizer.clip_gradient_norm}"
        )
        logging.info("EMA is not supported for PyTorch training")
        logging.info(f"Training precision: {model_cfg.dtype}")

    # Gradient accumulation counter
    micro_step_counter = 0

    # Training loop - iterate until we reach num_train_steps
    is_tty = sys.stderr.isatty()
    pbar = (
        tqdm.tqdm(
            total=config.num_train_steps,
            initial=global_step,
            desc="Training",
            unit="step",
            dynamic_ncols=True,
            colour="green",
            mininterval=1.0 if is_tty else 30.0,  # file logs: avoid flooding with carriage-return frames
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
            disable=not is_main,
        )
        if is_main
        else None
    )
    # Route logging through tqdm so INFO lines do not tear the progress bar.
    _redirect = logging_redirect_tqdm()
    _redirect.__enter__()
    wait_acc = 0.0  # seconds spent waiting on the data loader since the last log line
    nonfinite_skipped = 0
    nonfinite_consecutive = 0
    last_epoch_logged = global_step // steps_per_epoch

    def _timed(it):
        it = iter(it)
        while True:
            t_wait = time.perf_counter()
            try:
                b = next(it)
            except StopIteration:
                return
            yield b, time.perf_counter() - t_wait

    while global_step < config.num_train_steps:
        # Set epoch for distributed training
        if use_ddp and hasattr(loader, "set_epoch"):
            loader.set_epoch(global_step // len(loader))

        for batch_data, data_wait in _timed(loader):
            wait_acc += data_wait
            # Check if we've reached the target number of steps
            if global_step >= config.num_train_steps:
                break

            observation, actions = batch_data

            observation = jax.tree.map(lambda x: x.to(device), observation)  # noqa: PLW2901
            actions = actions.to(torch.float32)  # noqa: PLW2901
            actions = actions.to(device)  # noqa: PLW2901

            # Update LR
            for pg in optim.param_groups:
                pg["lr"] = lr_schedule(global_step)

            # Forward pass
            losses = model(observation, actions)
            if isinstance(losses, list | tuple):
                losses = torch.stack(losses)
            elif not isinstance(losses, torch.Tensor):
                losses = torch.tensor(losses, device=device, dtype=torch.float32)
            loss = losses.mean()

            # Scale loss for gradient accumulation
            grad_accum_steps = config.grad_accum_steps
            scaled_loss = loss / grad_accum_steps

            # Backward pass
            scaled_loss.backward()

            # Log memory usage after backward pass
            if global_step < 5 and is_main and torch.cuda.is_available():
                log_memory_usage(device, global_step, "after_backward")

            # Track accumulation micro-steps
            micro_step_counter += 1

            if micro_step_counter % grad_accum_steps == 0:
                # Gradient clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.optimizer.clip_gradient_norm)

                # NaN/Inf guard: one bad batch must not poison the weights of a multi-day run. Skip the update,
                # drop the accumulated grads, and abort only if it keeps happening (a real divergence).
                if not bool(torch.isfinite(grad_norm)):
                    nonfinite_skipped += 1
                    nonfinite_consecutive += 1
                    optim.zero_grad(set_to_none=True)
                    for param in model.parameters():
                        param.grad = None
                    if is_main:
                        logging.warning(
                            f"non-finite grad_norm at step {global_step}: optimizer step SKIPPED "
                            f"({nonfinite_skipped} skipped in total, {nonfinite_consecutive} in a row)"
                        )
                    if nonfinite_consecutive >= 20:
                        raise RuntimeError("20 consecutive non-finite gradient steps: training has diverged, aborting")
                    micro_step_counter = 0
                    global_step += 1
                    if pbar is not None:
                        pbar.update(1)
                    continue
                nonfinite_consecutive = 0

                # Optimizer step
                optim.step()
                optim.zero_grad(set_to_none=True)

                # Clear gradients more aggressively
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.detach_()
                        param.grad = None
            else:
                grad_norm = None
                # Not a full step, so skip the rest of this iteration
                continue

            # Collect stats
            if is_main:
                info = {
                    "loss": loss.item(),
                    "learning_rate": optim.param_groups[0]["lr"],
                    "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,
                }
                infos.append(info)

            if is_main and (global_step % config.log_interval == 0):
                elapsed = time.time() - start_time

                # Average stats over log interval
                avg_loss = sum(info["loss"] for info in infos) / len(infos)
                avg_lr = sum(info["learning_rate"] for info in infos) / len(infos)

                avg_grad_norm = None
                if any("grad_norm" in info for info in infos):
                    vals = [
                        info["grad_norm"] for info in infos if "grad_norm" in info and info["grad_norm"] is not None
                    ]
                    if len(vals) > 0:
                        avg_grad_norm = sum(vals) / len(vals)

                # Build log message
                n_steps_interval = max(1, len(infos))
                sec_per_step = elapsed / n_steps_interval
                samples_per_s = config.batch_size * config.grad_accum_steps / max(sec_per_step, 1e-9)
                eta_s = max(0, config.num_train_steps - global_step) * sec_per_step
                epoch_f = global_step / steps_per_epoch
                log_parts = [
                    f"step={global_step}/{config.num_train_steps}",
                    f"epoch={epoch_f:.2f}/{num_epochs_total:.0f}",
                    f"loss={avg_loss:.4f}",
                    f"lr={avg_lr:.2e}",
                ]
                if avg_grad_norm is not None:
                    log_parts.append(f"grad_norm={avg_grad_norm:.2f}")
                log_parts.append(f"{sec_per_step:.2f}s/step")
                log_parts.append(f"{samples_per_s:.1f}samples/s")
                log_parts.append(f"data_wait={100 * wait_acc / max(elapsed, 1e-9):.0f}%")
                log_parts.append(f"eta={eta_s / 3600:.2f}h")
                g = gpu_stats()
                if g:
                    log_parts.append(g)
                logging.info(" ".join(log_parts))
                wait_acc = 0.0

                # Log to wandb
                if config.wandb_enabled and len(infos) > 0:
                    log_payload = {
                        "loss": avg_loss,
                        "learning_rate": avg_lr,
                        "step": global_step,
                        "time_per_step": elapsed / config.log_interval,
                    }
                    if avg_grad_norm is not None:
                        log_payload["grad_norm"] = avg_grad_norm
                    wandb.log(log_payload, step=global_step)

                start_time = time.time()
                infos = []  # Reset stats collection

            global_step += 1
            # Save checkpoint using the new mechanism
            save_checkpoint(model, optim, global_step, config, is_main, data_config)

            # Update progress bar
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    {
                        "epoch": f"{global_step / steps_per_epoch:.2f}/{num_epochs_total:.0f}",
                        "loss": f"{loss.item():.4f}",
                        "lr": f"{optim.param_groups[0]['lr']:.2e}",
                    }
                )
            if is_main and global_step // steps_per_epoch > last_epoch_logged:
                last_epoch_logged = global_step // steps_per_epoch
                logging.info(
                    f"[epoch {last_epoch_logged}/{num_epochs_total:.0f} finished] step={global_step} "
                    f"last_loss={loss.item():.4f}"
                )

    # Close progress bar
    if pbar is not None:
        pbar.close()
    _redirect.__exit__(None, None, None)

    # Finish wandb run
    if is_main and config.wandb_enabled:
        wandb.finish()

    if is_main:
        _wait_for_sync()

    cleanup_ddp()


def main():
    init_logging()
    config = _config.cli()
    train_loop(config)


if __name__ == "__main__":
    main()
