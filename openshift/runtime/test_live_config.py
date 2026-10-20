import copy
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
import check_live_config as checker


class PendingRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.desired = yaml.safe_load((ROOT / "runtime/template.yaml").read_text())
        runtime = yaml.safe_load((ROOT / "versions.lock.yaml").read_text())["runtime"]
        # Exercise a pending release independently of the currently deployed pin.
        runtime["deployedImageDigest"] = "sha256:" + "0" * 64
        self.assertNotEqual(runtime["deployedImageDigest"], runtime["derivedImageDigest"])
        lock = patch.object(checker.yaml, "safe_load", return_value={"runtime": runtime})
        lock.start()
        self.addCleanup(lock.stop)
        self.live = copy.deepcopy(self.desired)
        self.live["spec"]["containers"][0]["image"] = runtime["derivedImageRepository"] + "@" + runtime["deployedImageDigest"]
        self.live["spec"]["containers"][0]["env"].insert(1, {"name": "RHOAI_CLUSTER_LOCAL", "value": "1"})

    def test_recorded_release_transition_is_explicitly_pending(self):
        with patch.object(checker, "get", return_value=self.live):
            self.assertTrue(checker.compare(self.desired, allow_pending_runtime=True))

    def test_strict_comparison_does_not_hide_pending_release(self):
        with patch.object(checker, "get", return_value=self.live):
            with self.assertRaises(AssertionError):
                checker.compare(self.desired)

    def test_pending_release_does_not_mask_other_configuration_drift(self):
        self.live["spec"]["containers"][0]["args"].append("--unexpected")
        with patch.object(checker, "get", return_value=self.live):
            with self.assertRaises(AssertionError):
                checker.compare(self.desired, allow_pending_runtime=True)


if __name__ == "__main__":
    unittest.main()
