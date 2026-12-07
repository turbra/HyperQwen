#!/usr/bin/env python3
"""Prepare the pinned fast target and DFlash2 drafter on a fresh PVC."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import yaml


LOCK = Path("/app/rhoai/versions.lock.yaml")
WORKSPACE = Path("/workspace")
RELEASE = WORKSPACE / "release"


def main():
    lock = yaml.safe_load(LOCK.read_text())
    if RELEASE.exists():
        raise SystemExit("release directory already exists; inspect or use a fresh PVC")
    WORKSPACE.mkdir(exist_ok=True)
    (WORKSPACE / "tmp").mkdir(exist_ok=True)
    (WORKSPACE / "hf-cache").mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update({
        "BASE_MODEL_DIR": str(WORKSPACE / "target-base"),
        "HF_REPO": lock["models"]["targetBase"]["repository"],
        "HF_REVISION": lock["models"]["targetBase"]["revision"],
        "FAST_OVERLAY_REVISION": lock["models"]["fastOverlay"]["revision"],
        "DFLASH2_DRAFTER_REVISION": lock["models"]["dflash2Drafter"]["revision"],
        "FAST_VARIANT": "1", "DFLASH2": "1", "SPEC": "dflash2",
        "HF_HOME": str(WORKSPACE / "hf-cache"),
        "TMPDIR": str(WORKSPACE / "tmp"),
    })
    subprocess.run(["bash", "/app/docker/prepare.sh"], env=env, cwd="/app", check=True)
    fast = WORKSPACE / "target-base-fast"
    draft = WORKSPACE / "Qwen3.8-27B-DFlash2-W4A16"
    if not fast.is_dir() or not draft.is_dir():
        raise SystemExit("required prepared target or DFlash2 drafter is missing")
    RELEASE.mkdir()
    fast.rename(RELEASE / "target")
    draft.rename(RELEASE / "drafter")
    for component in ("target", "drafter"):
        cache = RELEASE / component / ".cache"
        if cache.exists():
            if cache.is_symlink() or not cache.is_dir():
                raise SystemExit(f"unexpected preparation cache path: {cache}")
            shutil.rmtree(cache)
    command = ["/app/venv/bin/python", "/app/rhoai/artifact_manifest.py"]
    subprocess.run(command + ["create", "--root", str(RELEASE), "--lock", str(LOCK)], check=True)
    manifest = RELEASE / "manifest.json"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    subprocess.run(command + ["verify", "--root", str(RELEASE), "--lock", str(LOCK),
                              "--expected-sha256", digest,
                              "--model", str(RELEASE / "target"),
                              "--draft", str(RELEASE / "drafter")], check=True)
    print(f"prepared release manifest sha256:{digest}", flush=True)


if __name__ == "__main__":
    main()
