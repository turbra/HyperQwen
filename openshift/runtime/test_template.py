from pathlib import Path
import unittest

import yaml
from render_dashboard_template import render


HERE = Path(__file__).resolve().parent
LOCK = yaml.safe_load((HERE.parent / "versions.lock.yaml").read_text())
RUNTIME = yaml.safe_load((HERE / "template.yaml").read_text())
PROFILE = yaml.safe_load((HERE / "hardware-profile.yaml").read_text())


class RuntimeTemplateTests(unittest.TestCase):
    def test_metrics_only_sidecar_preserves_native_monitoring(self):
        annotations = RUNTIME["spec"]["annotations"]
        self.assertEqual(annotations["prometheus.io/port"], "9090")
        self.assertEqual(annotations["prometheus.io/path"], "/metrics")
        containers = RUNTIME["spec"]["containers"]
        self.assertEqual([c["name"] for c in containers],
                         ["kserve-container", "metrics-only"])
        metrics = containers[1]
        pin = LOCK["metricsProxy"]
        self.assertEqual(metrics["image"], pin["imageRepository"] + "@" + pin["imageDigest"])
        self.assertNotIn("command", metrics)
        self.assertNotIn("args", metrics)
        self.assertEqual(metrics["ports"],
                         [{"name": "metrics", "containerPort": 9090, "protocol": "TCP"}])
        self.assertEqual(metrics["readinessProbe"]["httpGet"],
                         {"path": "/metrics", "port": "metrics"})
        self.assertEqual(metrics["livenessProbe"]["tcpSocket"], {"port": "metrics"})
        self.assertEqual(metrics["volumeMounts"], [{"name": "metrics-tmp", "mountPath": "/tmp"}])
        self.assertEqual(metrics["env"], [{"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"}])
        for resources in metrics["resources"].values():
            self.assertEqual(set(resources), {"cpu", "memory"})
        security = metrics["securityContext"]
        self.assertTrue(security["runAsNonRoot"])
        self.assertTrue(security["readOnlyRootFilesystem"])
        self.assertFalse(security["allowPrivilegeEscalation"])
        self.assertNotIn("runAsUser", security)
        volume = next(v for v in RUNTIME["spec"]["volumes"] if v["name"] == "metrics-tmp")
        self.assertEqual(volume, {"name": "metrics-tmp", "emptyDir": {"sizeLimit": "16Mi"}})

    def test_dashboard_template_matches_runtime(self):
        template = yaml.safe_load((HERE / "dashboard-template.yaml").read_text())
        self.assertEqual(template, render())
        self.assertNotIn("namespace", template["objects"][0]["metadata"])
        self.assertEqual(template["metadata"]["annotations"]["opendatahub.io/modelServingSupport"], '["single"]')

    def test_pinned_single_user_runtime(self):
        self.assertEqual(RUNTIME["metadata"]["name"], "hyperqwen-27b")
        self.assertFalse(RUNTIME["spec"]["supportedModelFormats"][0]["autoSelect"])
        container = RUNTIME["spec"]["containers"][0]
        self.assertNotIn("command", container)
        self.assertEqual(container["args"], ["single"])
        self.assertEqual(container["image"],
                         LOCK["runtime"]["derivedImageRepository"] + "@" +
                         LOCK["runtime"]["derivedImageDigest"])
        env = {item["name"]: item for item in container["env"]}
        self.assertEqual(env["EXPECTED_MANIFEST_SHA256"]["value"],
                         LOCK["preparedArtifact"]["manifestSha256"])
        self.assertEqual(env["SERVED_MODEL_NAME"]["valueFrom"]["fieldRef"]["fieldPath"],
                         "metadata.labels['serving.kserve.io/inferenceservice']")
        for name, value in {"RHOAI_DEPLOYMENT": "1", "PREPARE": "0", "VERIFY": "1",
                            "HOST": "127.0.0.1",
                            "PORT": "8080", "SPEC": "dflash2",
                            "CTX": "fast", "MAX_LEN": "32768", "MAX_SEQS": "4",
                            "DFLASH_TOKENS": "7", "PREFIX_CACHE": "1"}.items():
            self.assertEqual(env[name]["value"], value)
        self.assertNotIn("EXTRA_ARGS", env)
        self.assertNotIn("RHOAI_CLUSTER_LOCAL", env)
        for kind in ("startupProbe", "readinessProbe", "livenessProbe"):
            probe = container[kind]
            self.assertNotIn("httpGet", probe)
            command = probe["exec"]["command"]
            self.assertEqual(command[:2], ["/app/venv/bin/python3.12", "-c"])
            self.assertEqual(command[2], 'import urllib.request\nurllib.request.urlopen("http://127.0.0.1:8080/health", timeout=3).close()\n')
            self.assertEqual(probe["timeoutSeconds"], 5)
            self.assertEqual(probe["periodSeconds"], 30 if kind == "livenessProbe" else 10)
            self.assertEqual(probe["failureThreshold"],
                             180 if kind == "startupProbe" else 3)

    def test_storage_and_gpu_are_scoped(self):
        volumes = {volume["name"]: volume for volume in RUNTIME["spec"]["volumes"]}
        self.assertEqual(volumes["compilation-cache"]["persistentVolumeClaim"]["claimName"],
                         "hyperqwen-compilation-cache")
        self.assertEqual(volumes["shm"]["emptyDir"]["medium"], "Memory")
        gpu = [item for item in PROFILE["spec"]["identifiers"]
               if item["identifier"] == "nvidia.com/gpu"]
        self.assertEqual(len(gpu), 1)
        self.assertEqual({key: gpu[0][key] for key in ("defaultCount", "minCount", "maxCount")},
                         {"defaultCount": 1, "minCount": 1, "maxCount": 1})


if __name__ == "__main__":
    unittest.main()
