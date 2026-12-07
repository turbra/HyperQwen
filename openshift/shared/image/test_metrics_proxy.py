"""Test the metrics image with local containers or an existing CPU-only test pod."""

import http.client
import json
import os
from pathlib import Path
import subprocess
import time
import unittest

import yaml


HERE = Path(__file__).resolve().parent
BACKEND = r'''
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
state = {"status": 200, "requests": []}
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.path.startswith('/control/'):
            state['status'] = int(self.path.rsplit('/', 1)[1])
            body = b'ok'; status = 200
        elif self.path == '/requests':
            body = json.dumps(state['requests']).encode(); status = 200
        else:
            body_length = int(self.headers.get('Content-Length', '0'))
            state['requests'].append({"method": self.command, "path": self.path,
                                      "headers": dict(self.headers),
                                      "body": self.rfile.read(body_length).decode()})
            body = b'# TYPE hyperqwen_metrics_test gauge\nhyperqwen_metrics_test 1\n'
            status = state['status'] if self.path == '/metrics' else 200
        self.send_response(status)
        self.send_header('Content-Type', 'text/plain; version=0.0.4')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    do_POST = do_GET
ThreadingHTTPServer(('127.0.0.1', 8080), Handler).serve_forever()
'''


class MetricsImageSourceTests(unittest.TestCase):
    def test_base_image_matches_lock(self):
        lock = yaml.safe_load((HERE.parents[1] / "qwen3.8-27b" / "versions.lock.yaml").read_text())
        first = (HERE / "metrics.Containerfile").read_text().splitlines()[0]
        self.assertEqual(first, "FROM " + lock["metricsProxy"]["upstreamImage"])
        self.assertRegex(first, r"@sha256:[a-f0-9]{64}$")

    def test_build_context_includes_only_required_configuration(self):
        ignore = (HERE / "metrics.Containerfile.containerignore").read_text().splitlines()
        self.assertEqual(ignore[0], "**")
        self.assertIn("!metrics-proxy.conf", ignore)


@unittest.skipUnless((os.environ.get("METRICS_TEST_IMAGE") and
                      os.environ.get("METRICS_BACKEND_IMAGE")) or
                     (os.environ.get("METRICS_TEST_POD") and
                      os.environ.get("METRICS_TEST_NAMESPACE") and
                      os.environ.get("METRICS_TEST_PORT")),
                     "provide local images or a port-forwarded CPU-only test pod")
class MetricsProxyContainerTests(unittest.TestCase):
    @classmethod
    def podman(cls, *args):
        result = subprocess.run(["podman", *args], text=True, capture_output=True,
                                timeout=90)
        if result.returncode:
            raise RuntimeError(result.stderr)
        return result.stdout.strip()

    @classmethod
    def setUpClass(cls):
        cls.cluster_pod = os.environ.get("METRICS_TEST_POD")
        if cls.cluster_pod:
            cls.port = int(os.environ["METRICS_TEST_PORT"])
            if not 1 <= cls.port <= 65535:
                raise ValueError("METRICS_TEST_PORT must be a valid local port")
            return
        prefix = f"hyperqwen-metrics-test-{os.getpid()}"
        cls.backend, cls.proxy = prefix + "-backend", prefix + "-proxy"
        cls.addClassCleanup(cls.cleanup)
        common = ("--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                  "--user=12345:0", "--memory=128m", "--pids-limit=64")
        cls.podman("run", "--detach", "--name", cls.backend, *common,
                   "--publish", "127.0.0.1::9090",
                   "--env", "PYTHONDONTWRITEBYTECODE=1",
                   "--env", "NVIDIA_VISIBLE_DEVICES=void",
                   "--env", "CUDA_VISIBLE_DEVICES=",
                   "--entrypoint", "/app/venv/bin/python3.12",
                   os.environ["METRICS_BACKEND_IMAGE"], "-u", "-c", BACKEND)
        cls.podman("run", "--detach", "--name", cls.proxy, *common,
                   "--network", "container:" + cls.backend,
                   "--tmpfs", "/tmp:rw,size=16m,mode=1777",
                   os.environ["METRICS_TEST_IMAGE"])
        address = cls.podman("port", cls.backend, "9090/tcp")
        host, port = address.rsplit(":", 1)
        if host != "127.0.0.1":
            raise RuntimeError("Test listener must remain host-loopback-only")
        cls.port = int(port)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            try:
                if cls.request("GET", "/metrics")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.2)
        raise RuntimeError("Metrics test container did not start: " +
                           cls.podman("logs", cls.proxy))

    @classmethod
    def cleanup(cls):
        for name in (cls.proxy, cls.backend):
            cls.podman("rm", "--force", "--ignore", name)

    @classmethod
    def request(cls, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=10)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    @classmethod
    def backend_get(cls, path):
        code = ("import urllib.request; print(urllib.request.urlopen(" +
                repr("http://127.0.0.1:8080" + path) + ").read().decode())")
        if cls.cluster_pod:
            result = subprocess.run([
                "oc", "exec", "-n", os.environ["METRICS_TEST_NAMESPACE"],
                cls.cluster_pod, "-c", "kserve-container", "--",
                "/app/venv/bin/python3.12", "-c", code], text=True,
                capture_output=True, timeout=30)
            if result.returncode:
                raise RuntimeError(result.stderr)
            return result.stdout.strip()
        return cls.podman("exec", cls.backend, "/app/venv/bin/python3.12", "-c", code)

    def test_metrics_pass_without_forwarding_client_credentials_or_body(self):
        before = len(json.loads(self.backend_get("/requests")))
        status, headers, body = self.request(
            "GET", "/metrics", body=b"discard this body",
            headers={"Authorization": "Bearer test-only-not-a-credential",
                     "Cookie": "test-only", "X-Untrusted": "discard"})
        self.assertEqual(status, 200)
        self.assertIn("text/plain", headers["Content-Type"])
        self.assertIn(b"hyperqwen_metrics_test 1\n", body)
        requests = [r for r in json.loads(self.backend_get("/requests"))[before:]
                    if r["path"] == "/metrics"]
        self.assertTrue(requests)
        for request in requests:
            self.assertEqual((request["method"], request["body"]), ("GET", ""))
            forwarded = {k.lower(): v for k, v in request["headers"].items()}
            for name in ("authorization", "cookie", "x-untrusted", "content-length"):
                self.assertNotIn(name, forwarded)
            self.assertEqual(forwarded["host"], "127.0.0.1:8080")

    def test_other_paths_and_methods_never_reach_backend(self):
        def forbidden_requests():
            # Health/readiness scrapes may run concurrently in the test pod.
            return [r for r in json.loads(self.backend_get("/requests"))
                    if r["method"] != "GET" or r["path"] not in ("/metrics", "/health")]

        before = forbidden_requests()
        for path in ("/", "/v1/models", "/v1/chat/completions", "/health",
                     "/metrics/", "/metrics?path=/v1/models", "/%6detrics",
                     "//metrics", "/x/../metrics", "/metrics/../v1/models"):
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 404)
        for method in ("HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
            for path in ("/metrics", "/v1/chat/completions"):
                with self.subTest(method=method, path=path):
                    self.assertEqual(self.request(method, path)[0], 405)
        self.assertEqual(forbidden_requests(), before)

    def test_upstream_failure_is_not_reported_as_success(self):
        self.backend_get("/control/503")
        try:
            self.assertEqual(self.request("GET", "/metrics")[0], 503)
        finally:
            self.backend_get("/control/200")


if __name__ == "__main__":
    unittest.main()
