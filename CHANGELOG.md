# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-18

### Added

- **Modular `tempo_sft` package (`src/tempo_sft/`)**: Separated lightweight edge deployment (`tempo_sft.robot`), data preparation (`tempo_sft.data`), training (`tempo_sft.train`), and multi-GPU inference server (`tempo_sft.server`) with strict dependency boundaries.
- **4-Task SFT Training (`pi05_piper_tempo`)**: Full LeRobot v2.1 dataset merging (`tempo-merge`), stride-16 SAM2.1 token caching (`tempo-precompute`), pipeline integrity verification (`tempo-verify`), and epoch-scheduled PyTorch `torchrun` launcher (`tempo-train`) preserving normalization stats in `configs/pi05_piper_tempo/piper_tempo_all/norm_stats.json`.
- **Multi-GPU WebSocket Inference Server (`tempo-server`)**: Concurrent `/motion` (30 Hz head frame stream -> `cuda:3` SAM2 encoder + `cuda:2` memory ring) and `/infer` (`cuda:0` SigLIP + Pi0.5 10-step flow-matching action chunker) pipeline with CUDA Graph denoiser compilation.
- **Interactive Real-Robot Edge Console (`tempo-console` & `tempo-e2e`)**: Direct-enable AgileX Piper 30 Hz controller (`move_js` MIT mode), dual V4L2 camera capture (`head` + `left_wrist`), keyboard & Web UI control (`:8765`), zero-reencode raw `.mjpgbin` recording, idle PyAV H.264 MP4 exporter, and smooth cosine return-home ramp (`[R]`).
- **4-Task Real-Robot Showcase & Latency Benchmarks**: Verified compressed dual-view execution videos (`assets/videos/task{0..3}_4x.mp4`), animated README previews (`assets/demos/task{0..3}_4x.webp`), architecture diagram (`assets/architecture.png`), and latency benchmarks (`assets/latency_benchmark.png`).
