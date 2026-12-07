"""Download the pinned Hub snapshot, verify each file, and convert on CPU."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

from huggingface_hub import snapshot_download

REPO = "RadixArk/Qwen4-35B-A3B-NVFP4"
REV = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
WORK = Path("/workspace")
source = WORK / "source"
target = WORK / "release" / "target"
with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true", timeout=60) as response:
    meta = json.load(response)
if meta["sha"] != REV:
    raise ValueError("Hub returned a different model revision")
snapshot_download(repo_id=REPO, revision=REV, local_dir=source, max_workers=2)
for file in meta["siblings"]:
    path = source / file["rfilename"]
    size = path.stat().st_size
    if size != file["size"]:
        raise ValueError(f"wrong size: {path.name}")
    with path.open("rb") as stream:
        if file.get("lfs"):
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
            expected = file["lfs"]["sha256"]
        else:
            actual = hashlib.sha1(f"blob {size}\0".encode() + stream.read()).hexdigest()
            expected = file["blobId"]
    if actual != expected:
        raise ValueError(f"source checksum mismatch: {path.name}")
print("Verified pinned source", REV, flush=True)
converter = Path("/scripts/convert_q4.py")
if hashlib.sha256(converter.read_bytes()).hexdigest() != "78e2ffc52be7efcdedc6cee5f0adaf33272b905141fd29937efb76bcb9fb547b":
    raise ValueError("converter checksum mismatch")
subprocess.run([sys.executable, str(converter), str(source), str(target),
                "--mtp", "quant", "--lm-head", "int8", "--embed", "nvfp4", "--dense", "int8"], check=True)
