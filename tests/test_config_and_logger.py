import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tempo_sft.config import (
    find_repo_root,
    load_data_config,
    load_robot_config,
    load_server_config,
    load_train_config,
)
from tempo_sft.logger import setup_logger
from tempo_sft.train.trainer import build_child_env, build_torchrun_command


class TestConfigAndLogger(unittest.TestCase):
    def test_norm_stats_file_matches_openpi_asset_layout(self) -> None:
        norm_file = REPO_ROOT / "configs" / "pi05_piper_tempo" / "piper_tempo_all" / "norm_stats.json"
        self.assertTrue(norm_file.is_file(), f"Missing asset norm_stats at {norm_file}")
        parsed = json.loads(norm_file.read_text(encoding="utf-8"))
        stats = parsed["norm_stats"]
        self.assertIn("state", stats)
        self.assertIn("actions", stats)
        self.assertEqual(len(stats["state"]["mean"]), 7)
        self.assertEqual(len(stats["actions"]["mean"]), 7)

    def test_cli_over_env_over_yaml_preserves_false_and_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            yaml_path = Path(tmp) / "robot.yaml"
            yaml_path.write_text(
                "\n".join(
                    [
                        "endpoint:",
                        '  server_url: "ws://10.0.0.1:8000"',
                        "robot:",
                        "  control_hz: 60",
                        "web:",
                        "  enabled: true",
                        "  port: 8765",
                        "recording:",
                        "  auto_record: true",
                    ]
                ),
                encoding="utf-8",
            )
            old_env = os.environ.get("TEMPO_SERVER_URL")
            try:
                os.environ["TEMPO_SERVER_URL"] = "ws://10.0.0.2:8001"
                # Env overrides YAML when CLI is None
                cfg_env = load_robot_config(yaml_path, {})
                self.assertEqual(cfg_env.server_url, "ws://10.0.0.2:8001")
                self.assertEqual(cfg_env.control_hz, 60.0)
                self.assertTrue(cfg_env.web.enabled)
                self.assertEqual(cfg_env.web.port, 8765)

                # Explicit False / 0 CLI values must not be swallowed
                cfg_cli = load_robot_config(
                    yaml_path,
                    {
                        "server_url": "ws://127.0.0.1:8999",
                        "web_enabled": False,
                        "auto_record": False,
                        "web_port": 0,
                        "control_hz": 30,
                    },
                )
                self.assertEqual(cfg_cli.server_url, "ws://127.0.0.1:8999")
                self.assertFalse(cfg_cli.web.enabled)
                self.assertFalse(cfg_cli.recording.auto_record)
                self.assertEqual(cfg_cli.web.port, 0)
                self.assertEqual(cfg_cli.control_hz, 30.0)
            finally:
                if old_env is None:
                    os.environ.pop("TEMPO_SERVER_URL", None)
                else:
                    os.environ["TEMPO_SERVER_URL"] = old_env

    def test_train_and_server_zero_false_overrides_and_locked_defaults(self) -> None:
        cfg_train = load_train_config(REPO_ROOT / "configs" / "train.yaml")
        self.assertEqual(cfg_train.config_name, "pi05_piper_tempo")
        self.assertEqual(cfg_train.epochs, 7)
        self.assertEqual(cfg_train.batch_size, 32)
        self.assertEqual(cfg_train.grad_accum_steps, 4)
        self.assertEqual(cfg_train.rolling_save_steps, 483)
        self.assertTrue(cfg_train.fused_adamw)
        self.assertTrue(cfg_train.skip_masked_cams)

        cmd = build_torchrun_command(cfg_train, REPO_ROOT / "scripts" / "train_pytorch.py")
        self.assertIn("--batch-size", cmd)
        self.assertIn("32", cmd)
        self.assertIn("--grad-accum-steps", cmd)
        self.assertIn("4", cmd)

        child_env = build_child_env(cfg_train, base_env={})
        self.assertEqual(child_env["TEMPO_EPOCHS"], "7")
        self.assertEqual(child_env["TEMPO_FUSED_ADAMW"], "1")
        self.assertEqual(child_env["TEMPO_SKIP_MASKED_CAMS"], "1")

        cfg_over = load_train_config(
            REPO_ROOT / "configs" / "train.yaml",
            {"fused_adamw": False, "epochs": 0},
        )
        self.assertFalse(cfg_over.fused_adamw)
        self.assertEqual(cfg_over.epochs, 0)

        cfg_srv = load_server_config(
            REPO_ROOT / "configs" / "server.yaml",
            {"compile_denoiser": False, "port": 0},
        )
        self.assertFalse(cfg_srv.compile_denoiser)
        self.assertEqual(cfg_srv.port, 0)
        self.assertEqual(cfg_srv.sampling_steps, 10)

        cfg_data = load_data_config(
            REPO_ROOT / "configs" / "data.yaml",
            {"skip_video_check": True, "workers": 0},
        )
        self.assertTrue(cfg_data.skip_video_check)
        self.assertEqual(cfg_data.workers, 0)

    def test_missing_config_and_invalid_log_level_errors(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_robot_config(Path(REPO_ROOT / "configs" / "does_not_exist.yaml"))
        with self.assertRaises(ValueError):
            setup_logger("tempo_sft.test_bad", "VERBOSE")

    def test_logger_format_stderr_and_no_color(self) -> None:
        code = (
            "import logging\n"
            "from tempo_sft.logger import setup_logger\n"
            "log = setup_logger('tempo_sft.sample', 'INFO', attach_root=True)\n"
            "logging.getLogger('tempo_sft.robot.ctrl').info('Started %s', 'task0')\n"
        )
        env = {**os.environ, "PYTHONPATH": str(SRC_ROOT), "NO_COLOR": "1"}
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        self.assertEqual(proc.stdout.strip(), "")
        self.assertRegex(
            proc.stderr.strip(),
            r"^\d{2}:\d{2}:\d{2} \| INFO\s+\| ctrl\s+\| Started task0$",
        )
        self.assertNotIn("\033[", proc.stderr)

    def test_repo_root_and_cli_help_entrypoints(self) -> None:
        self.assertEqual(find_repo_root(REPO_ROOT / "configs"), REPO_ROOT)
        env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
        for mod in (
            "tempo_sft.data.merge",
            "tempo_sft.data.precompute",
            "tempo_sft.data.verify",
            "tempo_sft.train.trainer",
            "tempo_sft.server.cli",
        ):
            proc = subprocess.run(
                [sys.executable, "-m", mod, "--help"],
                cwd=tempfile.gettempdir(),
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{mod} --help failed:\n{proc.stderr}")

        proc_print = subprocess.run(
            [sys.executable, "-m", "tempo_sft.train.trainer", "--print-command"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env={**env, "NO_COLOR": "1"},
        )
        self.assertEqual(proc_print.returncode, 0, msg=proc_print.stderr)
        self.assertIn("pi05_piper_tempo", proc_print.stdout)

    @unittest.skipUnless(
        importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("werkzeug") is not None,
        "robot UI dependencies (cv2/werkzeug) not installed",
    )
    def test_robot_package_has_no_heavy_gpu_imports(self) -> None:
        code = (
            "import sys\n"
            "import tempo_sft.robot.cli\n"
            "import tempo_sft.robot.controller\n"
            "import tempo_sft.robot.hardware\n"
            "import tempo_sft.robot.runtime\n"
            "import tempo_sft.robot.web_ui\n"
            "bad = [m for m in ('torch', 'jax', 'openpi', 'flax', 'transformers') if m in sys.modules]\n"
            "assert not bad, f'Unexpected heavy imports: {bad}'\n"
        )
        env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
