#!/usr/bin/env python3
"""Render a read-only S4 check from the completed release lock."""

import argparse
from pathlib import Path
import re
import sys

import yaml


HERE = Path(__file__).resolve().parent
LOCK = HERE.parent / "versions.lock.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suffix", default="", help="resource name suffix, for an independent reader")
    args = parser.parse_args()
    if args.suffix and not re.fullmatch(r"-[a-z0-9-]+", args.suffix):
        raise SystemExit("invalid resource suffix")
    lock = yaml.safe_load(LOCK.read_text())
    artifact = lock["preparedArtifact"]
    digest = artifact["manifestSha256"]
    prefix = artifact["s4Prefix"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise SystemExit("versions.lock.yaml has no prepared manifest SHA-256")
    if not isinstance(prefix, str) or not prefix.rstrip("/").endswith("sha256-" + digest):
        raise SystemExit("S4 prefix is not bound to the manifest SHA-256")
    template = (HERE / "fresh-reader-job.template.yaml").read_text()
    template = template.replace("hyperqwen-fresh-reader", "hyperqwen-fresh-reader" + args.suffix)
    rendered = template.replace("__S4_PREFIX__", prefix.strip("/"))
    rendered = rendered.replace("__MANIFEST_SHA256__", digest)
    script = (HERE.parents[1] / "shared/model/download_s4.py").read_text()
    configmap = {"apiVersion": "v1", "kind": "ConfigMap",
                 "metadata": {"name": "hyperqwen-fresh-reader" + args.suffix + "-script",
                              "namespace": "vllm"},
                 "data": {"download_s4.py": script}}
    sys.stdout.write(yaml.safe_dump(configmap, sort_keys=False) + "---\n" + rendered)


if __name__ == "__main__":
    main()
