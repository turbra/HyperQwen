#!/usr/bin/env python3
"""Read a published model release into a new PVC, without preparation state."""

import hashlib
import json
import os
from pathlib import Path
import re

import boto3
from botocore.client import Config
from boto3.s3.transfer import TransferConfig


ROOT = Path("/workspace")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    prefix = os.environ["S4_OBJECT_PREFIX"].strip("/") + "/"
    expected = os.environ["EXPECTED_MANIFEST_SHA256"]
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise SystemExit("invalid expected manifest SHA-256")
    if not prefix.endswith(f"sha256-{expected}/"):
        raise SystemExit("S4 prefix is not bound to the expected manifest")
    client = boto3.client("s3", endpoint_url=os.environ["AWS_S3_ENDPOINT"],
                          aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                          aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                          config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5}))
    transfer = TransferConfig(multipart_threshold=32 * 1024 * 1024,
                              multipart_chunksize=32 * 1024 * 1024,
                              max_concurrency=1)
    bucket = os.environ["AWS_S3_BUCKET"]
    ROOT.mkdir(exist_ok=True)
    manifest_file = ROOT / "manifest.json"
    client.download_file(bucket, prefix + "manifest.json", str(manifest_file), Config=transfer)
    if sha256(manifest_file) != expected:
        raise SystemExit("downloaded manifest does not match deployment pin")
    manifest = json.loads(manifest_file.read_text())
    components = ("target",) if manifest.get("schemaVersion") == 2 else ("target", "drafter")
    if set(manifest["components"]) != set(components):
        raise SystemExit("unexpected release components")
    for component in components:
        directory = ROOT / component
        directory.mkdir()
        for relative, record in manifest["components"][component].items():
            if (not isinstance(relative, str) or relative.startswith("/") or
                    any(segment in ("", ".", "..") for segment in relative.split("/"))):
                raise SystemExit("unsafe file path in release manifest")
            path = directory / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, prefix + component + "/" + relative, str(path),
                                 Config=transfer)
            if path.stat().st_size != record["size"] or sha256(path) != record["sha256"]:
                raise SystemExit(f"downloaded file mismatch: {component}/{relative}")
            print(f"verified {component}/{relative}", flush=True)
    print("fresh S4 reader: all file checksums PASS", flush=True)


if __name__ == "__main__":
    main()
