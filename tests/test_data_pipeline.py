import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tempo_sft.data.merge import FPS, merge_datasets

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
HAS_VIDEO_DEPS = (
    importlib.util.find_spec("av") is not None and importlib.util.find_spec("cv2") is not None
)


def make_synthetic_task(task_dir: Path, task_text: str, ep_lengths: list[int]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (task_dir / "meta").mkdir(parents=True, exist_ok=True)
    (task_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    for cam in ("observation.images.external", "observation.images.left"):
        (task_dir / "videos" / "chunk-000" / cam).mkdir(parents=True, exist_ok=True)

    info = {
        "robot_type": "piper",
        "fps": FPS,
        "features": {
            "observation.images.external": {"dtype": "video", "shape": [480, 640, 3]},
            "observation.images.left": {"dtype": "video", "shape": [480, 640, 3]},
            "observation.state": {"dtype": "float32", "shape": [7]},
            "action": {"dtype": "float32", "shape": [7]},
        },
    }
    (task_dir / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (task_dir / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": task_text}) + "\n", encoding="utf-8"
    )

    ep_lines: list[str] = []
    stat_lines: list[str] = []
    global_idx = 0
    for ep_idx, n in enumerate(ep_lengths):
        table = pa.table(
            {
                "episode_index": pa.array([ep_idx] * n, type=pa.int64()),
                "frame_index": pa.array(list(range(n)), type=pa.int64()),
                "index": pa.array(list(range(global_idx, global_idx + n)), type=pa.int64()),
                "task_index": pa.array([0] * n, type=pa.int64()),
                "timestamp": pa.array([i / float(FPS) for i in range(n)], type=pa.float64()),
                "observation.state": pa.array([[0.1] * 7 for _ in range(n)], type=pa.list_(pa.float32())),
                "action": pa.array([[0.2] * 7 for _ in range(n)], type=pa.list_(pa.float32())),
            }
        )
        pq.write_table(table, task_dir / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")
        for cam in ("observation.images.external", "observation.images.left"):
            (task_dir / "videos" / "chunk-000" / cam / f"episode_{ep_idx:06d}.mp4").write_bytes(b"mock-mp4")

        ep_lines.append(json.dumps({"episode_index": ep_idx, "tasks": [task_text], "length": n}))
        stat_lines.append(
            json.dumps(
                {
                    "episode_index": ep_idx,
                    "stats": {
                        "observation.images.external": {"mean": [0.5], "std": [0.2], "min": [0.0], "max": [1.0], "count": [n]},
                        "observation.images.left": {"mean": [0.5], "std": [0.2], "min": [0.0], "max": [1.0], "count": [n]},
                        "observation.state": {"mean": [0.1] * 7, "std": [0.0] * 7, "min": [0.1] * 7, "max": [0.1] * 7, "count": [n]},
                        "action": {"mean": [0.2] * 7, "std": [0.0] * 7, "min": [0.2] * 7, "max": [0.2] * 7, "count": [n]},
                    },
                }
            )
        )
        global_idx += n

    (task_dir / "meta" / "episodes.jsonl").write_text("\n".join(ep_lines) + "\n", encoding="utf-8")
    (task_dir / "meta" / "episodes_stats.jsonl").write_text("\n".join(stat_lines) + "\n", encoding="utf-8")


class TestDataPipeline(unittest.TestCase):
    @unittest.skipUnless(HAS_PYARROW, "pyarrow not installed")
    def test_merge_datasets_reindexes_and_remaps_cameras(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            out = root / "merged"
            make_synthetic_task(raw / "task_0", "Pick block into cup.", [3, 2])
            make_synthetic_task(raw / "task_1", "Pick tube into basket.", [4])

            errors = merge_datasets(raw, out, workers=1, skip_video_check=True)
            self.assertEqual(errors, [])

            info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
            self.assertEqual(info["total_episodes"], 3)
            self.assertEqual(info["total_frames"], 9)
            self.assertEqual(info["total_tasks"], 2)
            self.assertIn("observation.images.head", info["features"])
            self.assertIn("observation.images.left_wrist", info["features"])

            tasks = [json.loads(line) for line in (out / "meta" / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual([t["task_index"] for t in tasks], [0, 1])
            self.assertTrue((out / "videos" / "chunk-000" / "observation.images.head" / "episode_000002.mp4").is_file())

    @unittest.skipUnless(HAS_VIDEO_DEPS, "av/cv2 not installed")
    def test_mjpgbin_index_and_gap_hold_selection(self) -> None:
        from tempo_sft.robot.video_export import RECORD_HDR, index_mjpgbin, pick_frame_index

        ts_list = [1_000_000_000, 1_033_333_333, 1_250_000_000]
        self.assertEqual(pick_frame_index(ts_list, 900_000_000), 0)
        self.assertEqual(pick_frame_index(ts_list, 1_020_000_000), 1)
        # 间隔超过 100ms (1.033s -> 1.250s = 216.7ms) 时优先保持前一帧
        self.assertEqual(pick_frame_index(ts_list, 1_200_000_000), 1)
        self.assertEqual(pick_frame_index(ts_list, 1_260_000_000), 2)

        with tempfile.TemporaryDirectory() as tmp:
            mjpg = Path(tmp) / "front.mjpgbin"
            payloads = [b"frame0", b"frame1_longer"]
            with open(mjpg, "wb") as fp:
                for idx, data in enumerate(payloads):
                    fp.write(RECORD_HDR.pack(100 + idx * 33, 200 + idx, len(data)))
                    fp.write(data)
            # 模拟末尾截断帧，索引应安全忽略残缺尾部
            with open(mjpg, "ab") as fp:
                fp.write(struct.pack("<QQI", 999, 999, 50) + b"short")

            entries = index_mjpgbin(mjpg)
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0][0], 100)
            self.assertEqual(entries[1][3], len(payloads[1]))


if __name__ == "__main__":
    unittest.main()
