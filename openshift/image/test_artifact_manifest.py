import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("artifact_manifest.py")
spec = importlib.util.spec_from_file_location("artifact_manifest", SCRIPT)
manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest)
LOCK = Path(__file__).resolve().parents[1] / "versions.lock.yaml"


def safetensors(path):
    header = b'{"test":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"x")


class ArtifactManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        target = self.root / "target"
        draft = self.root / "drafter"
        target.mkdir()
        draft.mkdir()
        (target / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "compressed-tensors"}}))
        (target / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"test": "model-00001.safetensors"}}))
        safetensors(target / "model-00001.safetensors")
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            (target / name).write_text("{}")
        (draft / "config.json").write_text(json.dumps({
            "architectures": ["DFlash2DraftModel"],
            "quantization_config": {"quant_method": "compressed-tensors",
                                    "quantization_status": "compressed",
                                    "config_groups": {"group_0": {"weights": {"num_bits": 4}}}},
        }))
        safetensors(draft / "model.safetensors")
        self.lock = manifest.yaml.safe_load(LOCK.read_text())

    def seal(self):
        path = self.root / "manifest.json"
        path.write_bytes(manifest.canonical_bytes(manifest.make_manifest(self.root, self.lock)))
        return manifest.sha256(path)

    def check(self, digest):
        manifest.verify(self.root, self.lock, digest,
                        str(self.root / "target"), str(self.root / "drafter"))

    def test_fresh_reader_and_tamper(self):
        digest = self.seal()
        self.check(digest)
        (self.root / "drafter" / "model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "safetensors"):
            self.check(digest)

    def test_missing_or_unquantized_drafter(self):
        config = self.root / "drafter" / "config.json"
        config.unlink()
        with self.assertRaisesRegex(ValueError, "missing config"):
            self.seal()
        config.write_text(json.dumps({"architectures": ["DFlash2DraftModel"]}))
        with self.assertRaisesRegex(ValueError, "compressed 4-bit"):
            self.seal()

    def test_path_and_manifest_pin(self):
        digest = self.seal()
        with self.assertRaisesRegex(ValueError, "sealed target"):
            manifest.verify(self.root, self.lock, digest,
                            str(self.root / "drafter"), str(self.root / "drafter"))
        with self.assertRaisesRegex(ValueError, "deployment pin"):
            self.check("0" * 64)

    def test_symlink_rejected(self):
        (self.root / "target" / "linked").symlink_to("config.json")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.seal()

    def test_source_revision_mismatch(self):
        digest = self.seal()
        modified = json.loads(json.dumps(self.lock))
        modified["models"]["dflash2Drafter"]["revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "source revisions"):
            manifest.verify(self.root, modified, digest,
                            str(self.root / "target"), str(self.root / "drafter"))


if __name__ == "__main__":
    unittest.main()
