import hashlib
import json
from pathlib import Path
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

            weights = {"mtp.layers.0.mlp.experts.0.weight": "shard.safetensors",
                       "ple.ngram_embedding": "ple-ngram.safetensors"}
            for name in [*weights.values(), "empty.safetensors"]:
                tensors = {k: {"data_offsets": [0, 1]} for k, shard in weights.items() if shard == name}
                header = json.dumps(tensors).encode()
                (model / name).write_bytes(len(header).to_bytes(8, "little") + header + bytes(len(tensors)))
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
