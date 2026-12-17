"""Seal or verify a Qwen4 native-MTP model release."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

SOURCE = {"repository": "RadixArk/Qwen4-35B-A3B-NVFP4",
          "revision": "b5e5f103d0413640b83981af5b9cb932fd0e6d53",
          "hyperqwenRevision": "2a5254ec179596ae89143306c3afa85212851473",
          "converterRevision": "43203f06faeb6166ac24b9f83979a084576a181d",
          "conversion": ["--mtp", "quant", "--lm-head", "int8", "--embed", "nvfp4", "--dense", "int8"]}
REQUIRED = {"ple-ngram.safetensors", "model.safetensors.index.json", "config.json",
            "tokenization_qwen4.py", "encoding_qwen4.py", "tiktoken.model", "tokenizer_config.json"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    target = root / "target"
    if target.is_symlink() or not target.is_dir():
        raise ValueError("missing or linked model directory")
    files = {}
    for p in sorted(target.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"linked release file: {p}")
        if p.is_file():
            if not p.stat().st_size:
                raise ValueError(f"empty release file: {p}")
            files[p.relative_to(target).as_posix()] = {"size": p.stat().st_size, "sha256": digest(p)}
    if not REQUIRED <= files.keys():
        raise ValueError(f"missing Qwen4 model inputs: {REQUIRED - files.keys()}")
    weights = json.loads((target / "model.safetensors.index.json").read_bytes())["weight_map"]
    shards = set(weights.values())
    if not shards <= files.keys() or "ple-ngram.safetensors" not in shards:
        raise ValueError("index and checkpoint shards differ")
    # The converter moves PLE tensors into one shared shard and leaves some
    # numbered shards empty. Verify that every tensor still has an index entry.
    scales = {}
    for name in files:
        if not name.endswith(".safetensors"):
            continue
        with (target / name).open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= min(files[name]["size"] - 8, 100_000_000):
                raise ValueError(f"invalid safetensors header: {name}")
            tensors = json.loads(stream.read(size))
            for key, tensor in tensors.items():
                match = re.fullmatch(r"mtp\.layers\.0\.mlp\.experts\.(\d+)\.(gate_proj|up_proj)\.weight_scale_2", key)
                if not match:
                    continue
                start, end = tensor["data_offsets"]
                if (tensor["dtype"] != "F32" or end - start != 4
                        or not 0 <= start < end <= files[name]["size"] - 8 - size):
                    raise ValueError(f"invalid MTP scale: {key}")
                stream.seek(8 + size + start)
                scale, = struct.unpack("<f", stream.read(4))
                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError(f"invalid MTP scale: {key}")
                scales[match.groups()] = scale
        tensors.pop("__metadata__", None)
        if set(tensors) != {k for k, shard in weights.items() if shard == name}:
            raise ValueError(f"tensor index mismatch: {name}")
        if any(not 0 <= t["data_offsets"][0] <= t["data_offsets"][1] <= files[name]["size"] - 8 - size
               for t in tensors.values()):
            raise ValueError(f"invalid tensor offsets: {name}")
    # vLLM fuses gate and up into a single tensor with one global scale.
    for expert in range(256):
        gate = scales.get((str(expert), "gate_proj"))
        if gate is None or gate != scales.get((str(expert), "up_proj")):
            raise ValueError(f"missing or mismatched MTP scales for expert {expert}")
    config = json.loads((target / "config.json").read_bytes())
    if config["model_type"] != "qwen4_moe" or config["quantization_config"]["quant_method"] != "modelopt":
        raise ValueError("incompatible Qwen4 checkpoint")
    return {"schemaVersion": 2, "sources": SOURCE, "components": {"target": files}}


def verify(root, expected):
    manifest = root / "manifest.json"
    if not re.fullmatch("[0-9a-f]{64}", expected) or manifest.is_symlink() or digest(manifest) != expected:
        raise ValueError("release manifest digest mismatch")
    if json.loads(manifest.read_bytes()) != inventory(root):
        raise ValueError("mounted model differs from sealed release")
    print("Verified Qwen4 release", expected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args()
    if args.verify:
        verify(args.root, args.verify)
    else:
        manifest = args.root / "manifest.json"
        data = json.dumps(inventory(args.root), sort_keys=True, separators=(",", ":")).encode() + b"\n"
        with manifest.open("xb") as stream:
            stream.write(data)
        print("Sealed Qwen4 release", digest(manifest))
