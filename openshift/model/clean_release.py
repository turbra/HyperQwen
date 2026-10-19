#!/usr/bin/env python3
"""Derive a cache-free serving release from the already verified preparation PVC."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess


SOURCE = Path("/workspace/release")
TARGET = Path("/workspace/release-v2")
LOCK = Path("/app/rhoai/versions.lock.yaml")
VERIFIER = "/app/rhoai/artifact_manifest.py"


def copy_components(source, target):
    target.mkdir()
    for component in ("target", "drafter"):
        shutil.copytree(source / component, target / component, copy_function=os.link,
                        ignore=lambda _directory, names: {".cache"} & set(names))


def main():
    digest = os.environ["SOURCE_MANIFEST_SHA256"]
    if TARGET.exists():
        raise SystemExit("clean release already exists; inspect before retrying")
    subprocess.run(["/app/venv/bin/python", VERIFIER, "verify", "--root", str(SOURCE),
                    "--lock", str(LOCK), "--expected-sha256", digest,
                    "--model", str(SOURCE / "target"), "--draft", str(SOURCE / "drafter")],
                   check=True)
    copy_components(SOURCE, TARGET)
    subprocess.run(["/app/venv/bin/python", VERIFIER, "create", "--root", str(TARGET),
                    "--lock", str(LOCK)], check=True)
    new_digest = hashlib.sha256((TARGET / "manifest.json").read_bytes()).hexdigest()
    subprocess.run(["/app/venv/bin/python", VERIFIER, "verify", "--root", str(TARGET),
                    "--lock", str(LOCK), "--expected-sha256", new_digest,
                    "--model", str(TARGET / "target"), "--draft", str(TARGET / "drafter")],
                   check=True)
    print(f"cache-free release manifest sha256:{new_digest}", flush=True)


if __name__ == "__main__":
    main()
