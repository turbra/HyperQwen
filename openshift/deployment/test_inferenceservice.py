from pathlib import Path
import unittest

import yaml


HERE = Path(__file__).resolve().parent
LOCK = yaml.safe_load((HERE.parent / "versions.lock.yaml").read_text())
ISVC = yaml.safe_load((HERE / "inferenceservice.yaml").read_text())


class InferenceServiceTests(unittest.TestCase):
    def test_explicit_authenticated_replacement(self):
        metadata = ISVC["metadata"]
        predictor = ISVC["spec"]["predictor"]
        model = predictor["model"]
        self.assertEqual(metadata["annotations"]["security.opendatahub.io/enable-auth"], "true")
        self.assertEqual(metadata["labels"]["networking.kserve.io/visibility"], "exposed")
        self.assertEqual(metadata["annotations"]["serving.kserve.io/deploymentMode"], "Standard")
        self.assertEqual(predictor["deploymentStrategy"]["type"], "Recreate")
        self.assertFalse(predictor["enableServiceLinks"])
        self.assertEqual((predictor["minReplicas"], predictor["maxReplicas"]), (1, 1))
        self.assertEqual(model["runtime"], "hyperqwen-27b")
        self.assertNotIn("args", model)
        self.assertNotIn("command", model)
        self.assertEqual(model["storage"]["path"].strip("/"),
                         LOCK["preparedArtifact"]["s4Prefix"])
        self.assertEqual(metadata["annotations"]["opendatahub.io/connection-path"],
                         model["storage"]["path"])
        for bound in ("requests", "limits"):
            self.assertEqual(model["resources"][bound]["nvidia.com/gpu"], "1")

    def test_caller_authentication_is_scoped_and_has_no_credentials(self):
        objects = list(yaml.safe_load_all((HERE / "authentication.yaml").read_text()))
        by_kind = {obj["kind"]: obj for obj in objects}
        self.assertEqual(by_kind["ServiceAccount"]["metadata"]["name"], "hyperqwen-27b-sa")
        self.assertEqual(by_kind["Role"]["rules"], [{"apiGroups": ["serving.kserve.io"],
                         "resources": ["inferenceservices"], "resourceNames": ["hyperqwen-27b"],
                         "verbs": ["get"]}])
        self.assertEqual(by_kind["RoleBinding"]["subjects"][0]["name"], "hyperqwen-27b-sa")
        secret = by_kind["Secret"]
        self.assertEqual(secret["type"], "kubernetes.io/service-account-token")
        self.assertEqual(secret["metadata"]["annotations"]["kubernetes.io/service-account.name"], "hyperqwen-27b-sa")
        self.assertNotIn("data", secret)
        self.assertNotIn("stringData", secret)


if __name__ == "__main__":
    unittest.main()
