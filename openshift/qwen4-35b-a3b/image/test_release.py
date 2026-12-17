import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from release import REQUIRED, inventory, verify


class ReleaseVerification(unittest.TestCase):
    def test_model_bytes_verified_before_loading_tokenizer_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "target"
            model.mkdir()
            for name in REQUIRED:
                (model / name).write_bytes(b"fixture")

            weights = {f"mtp.layers.0.mlp.experts.{i}.{proj}.weight_scale_2": "shard.safetensors"
                       for i in range(256) for proj in ("gate_proj", "up_proj")}
            weights["ple.ngram_embedding"] = "ple-ngram.safetensors"
            for name in {*weights.values(), "empty.safetensors"}:
                keys = [k for k, shard in weights.items() if shard == name]
                tensors = {k: {"dtype": "F32", "shape": [], "data_offsets": [4*i, 4*i+4]}
                           for i, k in enumerate(keys)}
                header = json.dumps(tensors).encode()
                (model / name).write_bytes(len(header).to_bytes(8, "little") + header
                                           + struct.pack("<f", 1.0) * len(tensors))
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
            (model / "config.json").write_text(json.dumps({"model_type": "qwen4_moe",
                                                           "quantization_config": {"quant_method": "modelopt"}}))
            seal = json.dumps(inventory(root)).encode()
            (root / "manifest.json").write_bytes(seal)
            expected = hashlib.sha256(seal).hexdigest()
            verify(root, expected)
            (model / "encoding_qwen4.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "differs"):
                verify(root, expected)
            with (model / "shard.safetensors").open("r+b") as shard:
                shard.seek(-4, 2)
                shard.write(struct.pack("<f", 2.0))
            with self.assertRaisesRegex(ValueError, "mismatched MTP scales for expert 255"):
                inventory(root)
            (model / "shard.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
            (model / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": {"ple.ngram_embedding": "ple-ngram.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "missing or mismatched MTP scales for expert 0"):
                inventory(root)
