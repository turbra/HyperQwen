#!/usr/bin/env python3
"""Create and verify the sealed target/drafter artifact used by RHOAI."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import yaml


COMPONENTS = ("target", "drafter")
REQUIRED = {
    "target": ("config.json", "model.safetensors.index.json", "tokenizer.json",
               "tokenizer_config.json", "chat_template.jinja"),
    "drafter": ("config.json", "model.safetensors"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reject_symlinks(root):
    if root.is_symlink():
        raise ValueError(f"symlink is not allowed: {root}")
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(base, name)
            if path.is_symlink():
                raise ValueError(f"symlink is not allowed: {path}")


def component_files(root, component):
    directory = root / component
    if not directory.is_dir():
        raise ValueError(f"missing component: {directory}")
    reject_symlinks(directory)
    for name in REQUIRED[component]:
        if not (directory / name).is_file():
            raise ValueError(f"{component} missing {name}")
    config = json.loads((directory / "config.json").read_text())
    if component == "drafter":
        quant = config.get("quantization_config") or {}
        groups = quant.get("config_groups") or {}
        if (config.get("architectures") != ["DFlash2DraftModel"]
                or quant.get("quant_method") != "compressed-tensors"
                or quant.get("quantization_status") != "compressed"
                or not any((g.get("weights") or {}).get("num_bits") == 4
                           for g in groups.values())):
            raise ValueError("drafter is not the compressed 4-bit DFlash2 model")
        shards = {"model.safetensors"}
    else:
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        weights = index.get("weight_map") or {}
        shards = set(weights.values())
        if not shards or any(not isinstance(shard, str) or "/" in shard or shard.startswith(".")
                             or not (directory / shard).is_file() for shard in shards):
            raise ValueError("target index references missing or unsafe shards")
        if (config.get("quantization_config") or {}).get("quant_method") != "compressed-tensors":
            raise ValueError("target is not a compressed-tensors checkpoint")
    for shard in shards:
        path = directory / shard
        with path.open("rb") as stream:
            header_size_bytes = stream.read(8)
            if len(header_size_bytes) != 8:
                raise ValueError(f"truncated safetensors shard: {path}")
            header_size = struct.unpack("<Q", header_size_bytes)[0]
            if not 0 < header_size < 100_000_000 or 8 + header_size > path.stat().st_size:
                raise ValueError(f"invalid safetensors header: {path}")
            header = json.loads(stream.read(header_size))
            if not isinstance(header, dict):
                raise ValueError(f"invalid safetensors header: {path}")
            tensors = {key: value for key, value in header.items() if key != "__metadata__"}
            if not tensors:
                raise ValueError(f"invalid safetensors header: {path}")
            if component == "target" and not {key for key, mapped in weights.items()
                                               if mapped == shard} <= tensors.keys():
                raise ValueError(f"target index does not match shard tensors: {path}")
            data_size = path.stat().st_size - 8 - header_size
            if any(not isinstance(value, dict) or "data_offsets" not in value
                   for value in tensors.values()):
                raise ValueError(f"invalid safetensors tensor metadata: {path}")
            offsets = [value["data_offsets"] for value in tensors.values()]
            if any(not isinstance(pair, list) or len(pair) != 2 or
                   not all(isinstance(n, int) for n in pair) or
                   not 0 <= pair[0] < pair[1] <= data_size for pair in offsets):
                raise ValueError(f"invalid safetensors tensor offsets: {path}")
            end = max(pair[1] for pair in offsets)
            if 8 + header_size + end > path.stat().st_size:
                raise ValueError(f"truncated safetensors data: {path}")
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            rel = path.relative_to(directory).as_posix()
            files[rel] = {"sha256": sha256(path), "size": path.stat().st_size}
    return files


def expected_sources(lock):
    return {
        "sourceCommit": lock["source"]["commit"],
        "targetBase": lock["models"]["targetBase"],
        "fastOverlay": lock["models"]["fastOverlay"],
        "dflash2Drafter": lock["models"]["dflash2Drafter"],
        "preparationTooling": lock["preparationTooling"],
        "artifactManifestToolSha256": sha256(Path(__file__)),
    }


def make_manifest(root, lock):
    return {
        "schemaVersion": 1,
        "sources": expected_sources(lock),
        "preparation": {"targetVariant": "fast", "speculation": "dflash2",
                        "cpuOnly": True},
        "components": {component: component_files(root, component)
                       for component in COMPONENTS},
    }


def canonical_bytes(manifest):
    return (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()


def verify(root, lock, expected_digest, model, draft):
    if not expected_digest or len(expected_digest) != 64 or any(c not in "0123456789abcdef" for c in expected_digest):
        raise ValueError("EXPECTED_MANIFEST_SHA256 must be a lowercase SHA-256")
    if not model or not draft:
        raise ValueError("MODEL and DRAFT must be set")
    reject_symlinks(root)
    if Path(model) != root / "target" or Path(model).is_symlink():
        raise ValueError("MODEL does not point to the sealed target")
    if Path(draft) != root / "drafter" or Path(draft).is_symlink():
        raise ValueError("DRAFT does not point to the sealed drafter")
    manifest_file = root / "manifest.json"
    if sha256(manifest_file) != expected_digest:
        raise ValueError("release manifest SHA-256 does not match deployment pin")
    manifest = json.loads(manifest_file.read_text())
    if canonical_bytes(manifest) != manifest_file.read_bytes():
        raise ValueError("release manifest is not canonical JSON")
    actual = make_manifest(root, lock)
    if manifest != actual:
        raise ValueError("artifact contents or source revisions do not match release manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("create", "verify"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--model")
    parser.add_argument("--draft")
    args = parser.parse_args()
    try:
        lock = yaml.safe_load(args.lock.read_text())
        if args.root.is_symlink():
            raise ValueError(f"symlink is not allowed: {args.root}")
        root = args.root.resolve(strict=True)
        if args.command == "create":
            reject_symlinks(root)
            manifest = make_manifest(root, lock)
            path = root / "manifest.json"
            if path.exists():
                raise ValueError("manifest.json already exists; use a clean preparation directory")
            path.write_bytes(canonical_bytes(manifest))
            print(f"artifact manifest SHA-256: {sha256(path)}")
        else:
            verify(root, lock, args.expected_sha256, args.model, args.draft)
            print("artifact manifest and all model files: PASS")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"artifact verification failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
