import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("apply_runtime_patches.py")
FILES = (
    "docker/entrypoint.sh", "docker/prepare.sh", "single-user/start_qwen.sh",
    "verify.sh", "prepare/fetch_fast_variant.py", "prepare/fetch_dflash2.py",
    "launcher_common.sh",
)


class RuntimePatchTests(unittest.TestCase):
    def test_projected_upstream_contract(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            for name in FILES:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REPO / name, target)
            env = os.environ.copy()
            env["RHOAI_PATCH_ROOT"] = workspace
            subprocess.run(["python3", str(PATCH)], env=env, check=True, capture_output=True)
            subprocess.run(["bash", "-n", *(str(root / name) for name in FILES if name.endswith(".sh"))], check=True)
            subprocess.run(["python3", "-m", "py_compile",
                            *(str(root / name) for name in FILES if name.endswith(".py"))], check=True)
            entrypoint = (root / "docker/entrypoint.sh").read_text()
            self.assertLess(entrypoint.index("invalid RHOAI mode"),
                            entrypoint.index("bash docker/prepare.sh"))
            self.assertNotIn('[ "$#" -eq 0 ]', entrypoint)
            self.assertIn('runtime_args.py launch "$@"', entrypoint)
            self.assertIn('runtime_args.py" exec "$@"',
                          (root / "launcher_common.sh").read_text())
            self.assertIn('[ "${HOST:-}" = 127.0.0.1 ]', entrypoint)
            self.assertLess(entrypoint.index("artifact_manifest.py verify"),
                            entrypoint.index("bash verify.sh --no-server"))
            self.assertIn('"${SERVED_MODEL_NAME:-qwen3.8-27b}"',
                          (root / "single-user/start_qwen.sh").read_text())
            self.assertIn('DRAFT=${DRAFT:-', (root / "verify.sh").read_text())
            verifier = (root / "verify.sh").read_text()
            self.assertNotIn('RHOAI owns the configured authentication and routing boundary', verifier)
            self.assertNotIn('RHOAI_DEPLOYMENT', verifier)
            self.assertIn('*) fail "no API key and HOST=$HOST:', verifier)
            self.assertIn('revision=os.environ["FAST_OVERLAY_REVISION"]',
                          (root / "prepare/fetch_fast_variant.py").read_text())
            self.assertIn('revision=os.environ["DFLASH2_DRAFTER_REVISION"]',
                          (root / "prepare/fetch_dflash2.py").read_text())


if __name__ == "__main__":
    unittest.main()
