import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("download_s4.py")
spec = importlib.util.spec_from_file_location("download_s4", SCRIPT)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


class FakeS3:
    def __init__(self, objects):
        self.objects = objects
        self.transfer_config = None

    def download_file(self, bucket, key, filename, Config=None):
        self.transfer_config = Config
        Path(filename).write_bytes(self.objects[key])


class FreshReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        target = b"target-weights"
        draft = b"draft-weights"
        manifest = {"components": {
            "target": {"model.bin": {"size": len(target), "sha256": hashlib.sha256(target).hexdigest()}},
            "drafter": {"model.bin": {"size": len(draft), "sha256": hashlib.sha256(draft).hexdigest()}},
        }}
        manifest_bytes = json.dumps(manifest).encode()
        self.digest = hashlib.sha256(manifest_bytes).hexdigest()
        self.prefix = f"RedHatAI/HyperQwen/sha256-{self.digest}/"
        self.objects = {self.prefix + "manifest.json": manifest_bytes,
                        self.prefix + "target/model.bin": target,
                        self.prefix + "drafter/model.bin": draft}
        self.env = {"S4_OBJECT_PREFIX": self.prefix,
                    "EXPECTED_MANIFEST_SHA256": self.digest,
                    "AWS_S3_BUCKET": "test-bucket", "AWS_S3_ENDPOINT": "https://example.test",
                    "AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test"}

    def read(self):
        fake = FakeS3(self.objects)
        with patch.object(reader, "ROOT", self.root), \
                patch.object(reader.boto3, "client", return_value=fake), \
                patch.dict(reader.os.environ, self.env):
            reader.main()
        return fake

    def test_fresh_read(self):
        fake = self.read()
        self.assertEqual((self.root / "target/model.bin").read_bytes(), b"target-weights")
        self.assertEqual((self.root / "drafter/model.bin").read_bytes(), b"draft-weights")
        self.assertEqual(fake.transfer_config.max_concurrency, 1)
        self.assertEqual(fake.transfer_config.multipart_chunksize, 32 * 1024 * 1024)

    def test_corrupt_model_rejected(self):
        self.objects[self.prefix + "drafter/model.bin"] = b"corrupt"
        with self.assertRaisesRegex(SystemExit, "downloaded file mismatch"):
            self.read()


if __name__ == "__main__":
    unittest.main()
