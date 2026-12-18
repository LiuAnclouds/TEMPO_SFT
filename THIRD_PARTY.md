# Third-Party Notices and Attributions

`TEMPO-SFT` builds upon open-source robotics and vision foundations. Each external component retains its original license terms.

| Component | Upstream Project | License | Usage in This Repository |
| :--- | :--- | :--- | :--- |
| **OpenPI** | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | Apache-2.0 (+ Gemma Terms) | Base `pi0.5` policy architecture, transforms, LeRobot loader, and training loop under `src/openpi/` and `src/openpi_client/` |
| **Gemma / PaliGemma** | Google Gemma Weights License | See [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt) | Language/vision backbone weights and custom `transformers` compatibility patches under `src/openpi/models_pytorch/transformers_replace/` |
| **SAM 2.1** | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) | Apache-2.0 | Causal streaming visual memory encoder (`sam2.1_hiera_tiny.pt`) for offline token precomputation and real-time `/motion` inference |
| **Piper SDK** | AgileX Robotics `piper_sdk` | MIT | Real-time SocketCAN driver (`C_PiperInterface_V3`) for the 6-DOF Piper arm and parallel gripper |
| **LeRobot v2.1** | [huggingface/lerobot](https://github.com/huggingface/lerobot) | Apache-2.0 | Standardized episode parquet + H.264 dataset format |
| **Web & Media Stack** | Flask, Werkzeug, PyAV, OpenCV, WebSockets | BSD-3 / MIT | Lightweight edge dashboard, dual-camera V4L2 capture, and H.264 MP4 recording |
