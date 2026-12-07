import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from botocore.exceptions import ClientError


SCRIPT = Path(__file__).with_name("publish_s4.py")
spec = importlib.util.spec_from_file_location("publish_s4", SCRIPT)
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.upload_order = []
        self.transfer_config = None

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ContentLength": len(self.objects[Key])}

    def upload_file(self, Filename, Bucket, Key, Config=None):
        if Config is not None:
            self.transfer_config = Config
        self.objects[Key] = Path(Filename).read_bytes()
        self.upload_order.append(Key)


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        components = {}
        for name in ("target", "drafter"):
            directory = self.root / name
            directory.mkdir()
            data = (name + "-bytes").encode()
            (directory / "file.bin").write_bytes(data)
            components[name] = {"file.bin": {"size": len(data),
                                             "sha256": hashlib.sha256(data).hexdigest()}}
        (self.root / "manifest.json").write_text(json.dumps({"components": components}))
        self.fake = FakeS3()
        self.env = {"AWS_S3_BUCKET": "test-bucket", "AWS_S3_ENDPOINT": "https://example.test",
                    "AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test",
                    "S4_PREFIX_BASE": "RedHatAI/HyperQwen"}

    def publish(self):
        with patch.object(publisher, "ROOT", self.root), \
                patch.object(publisher.boto3, "client", return_value=self.fake), \
                patch.dict(publisher.os.environ, self.env):
            publisher.main()

    def test_manifest_uploaded_last(self):
        self.publish()
        self.assertEqual(len(self.fake.upload_order), 3)
        self.assertTrue(self.fake.upload_order[-1].endswith("/manifest.json"))
        self.assertIn("/sha256-", self.fake.upload_order[-1])
        self.assertEqual(self.fake.transfer_config.max_concurrency, 1)
        self.assertEqual(self.fake.transfer_config.multipart_chunksize, 32 * 1024 * 1024)

    def test_changed_or_symlinked_file_fails_before_upload(self):
        (self.root / "drafter" / "file.bin").write_bytes(b"changed")
        with self.assertRaisesRegex(SystemExit, "sealed file changed"):
            self.publish()
        self.assertFalse(self.fake.upload_order)
        (self.root / "drafter" / "file.bin").unlink()
        (self.root / "drafter" / "file.bin").symlink_to(self.root / "target" / "file.bin")
        with self.assertRaisesRegex(SystemExit, "symlink"):
            self.publish()
        self.assertFalse(self.fake.upload_order)

    def test_qwen4_native_mtp_release_has_no_separate_drafter(self):
        path = self.root / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest.update(schemaVersion=2)
        del manifest["components"]["drafter"]
        path.write_text(json.dumps(manifest))
        self.publish()
        self.assertEqual(len(self.fake.upload_order), 2)
        self.assertTrue(self.fake.upload_order[0].endswith("/target/file.bin"))

    def test_unknown_release_root_rejected(self):
        with patch.dict(publisher.os.environ, {**self.env, "RELEASE_ROOT": "/tmp/elsewhere"}):
            with self.assertRaisesRegex(SystemExit, "invalid release root"):
                publisher.main()

    def test_zero_byte_file_rejected_before_upload(self):
        empty = self.root / "drafter" / "empty.lock"
        empty.touch()
        manifest = json.loads((self.root / "manifest.json").read_text())
        manifest["components"]["drafter"]["empty.lock"] = {
            "size": 0, "sha256": hashlib.sha256(b"").hexdigest()}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(SystemExit, "zero-byte file"):
            self.publish()
        self.assertFalse(self.fake.upload_order)


if __name__ == "__main__":
    unittest.main()
