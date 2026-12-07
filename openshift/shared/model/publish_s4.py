#!/usr/bin/env python3
"""Publish a sealed release to S4, with manifest.json written last."""

import hashlib
import json
import os
from pathlib import Path
import re

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError
from boto3.s3.transfer import TransferConfig


ROOT = Path("/workspace/release")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    override = os.environ.get("RELEASE_ROOT")
    if override and override != "/workspace/release-v2":
        raise SystemExit("invalid release root override")
    root = Path(override) if override else ROOT
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink():
        raise SystemExit("release manifest must not be a symlink")
    manifest = json.loads(manifest_path.read_text())
    digest = sha256(manifest_path)
    files = []
    components = ("target",) if manifest.get("schemaVersion") == 2 else ("target", "drafter")
    if set(manifest["components"]) != set(components):
        raise SystemExit("unexpected release components")
    for component in components:
        expected = manifest["components"][component]
        directory = root / component
        if directory.is_symlink() or any(path.is_symlink() for path in directory.rglob("*")):
            raise SystemExit(f"{component} contains a symlink")
        actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
        if actual != set(expected):
            raise SystemExit(f"{component} file set changed after sealing")
        for relative, record in expected.items():
            if record["size"] == 0:
                raise SystemExit(f"zero-byte file is incompatible with the KServe S4 reader: {component}/{relative}")
            path = directory / relative
            if path.is_symlink() or path.stat().st_size != record["size"] or sha256(path) != record["sha256"]:
                raise SystemExit(f"sealed file changed: {component}/{relative}")
            files.append((path, f"{component}/{relative}"))
    bucket = os.environ["AWS_S3_BUCKET"]
    base = os.environ.get("S4_PREFIX_BASE", "RedHatAI/HyperQwen").strip("/")
    if not base or any(not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", segment)
                       or segment in (".", "..") for segment in base.split("/")):
        raise SystemExit("invalid S4 prefix base")
    prefix = f"{base}/sha256-{digest}/"
    client = boto3.client("s3", endpoint_url=os.environ["AWS_S3_ENDPOINT"],
                          aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                          aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                          config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5}))
    manifest_key = prefix + "manifest.json"
    try:
        client.head_object(Bucket=bucket, Key=manifest_key)
    except ClientError as exc:
        if exc.response["Error"].get("Code") not in ("404", "NoSuchKey", "NotFound"):
            raise
    else:
        raise SystemExit("release manifest already exists at the content-addressed prefix")
    # S4's small gateway restarted under four concurrent 64 MiB parts.
    # Keep a single moderate part in flight to avoid overwhelming it.
    transfer = TransferConfig(multipart_threshold=32 * 1024 * 1024,
                              multipart_chunksize=32 * 1024 * 1024,
                              max_concurrency=1)
    for path, relative in files:
        client.upload_file(str(path), bucket, prefix + relative, Config=transfer)
        head = client.head_object(Bucket=bucket, Key=prefix + relative)
        if head["ContentLength"] != path.stat().st_size:
            raise SystemExit(f"S4 size mismatch: {relative}")
        print(f"uploaded {relative}", flush=True)
    client.upload_file(str(manifest_path), bucket, manifest_key)
    head = client.head_object(Bucket=bucket, Key=manifest_key)
    if head["ContentLength"] != manifest_path.stat().st_size:
        raise SystemExit("S4 manifest size mismatch")
    print(f"published s4://{bucket}/{prefix} manifest sha256:{digest}", flush=True)


if __name__ == "__main__":
    main()
