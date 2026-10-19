#!/usr/bin/env python3
"""Read-only comparison of committed desired configuration with live resources."""

import copy
import argparse
import json
from pathlib import Path
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[1]


def get(obj):
    meta = obj["metadata"]
    return json.loads(subprocess.check_output([
        "oc", "-n", meta["namespace"], "get", obj["kind"] + "." + obj["apiVersion"].split("/")[0]
        if "/" in obj["apiVersion"] else obj["kind"], meta["name"], "-o", "json"], text=True))


def compare(obj, allow_pending_runtime=False):
    meta = obj["metadata"]
    pending_image = False
    if obj["kind"] == "Secret":
        # Select metadata/type only. Never return or persist Secret data.
        for field, expected in [(".type", obj["type"]),
                                ('.metadata.annotations.kubernetes\\.io/service-account\\.name',
                                 meta["annotations"]["kubernetes.io/service-account.name"])]:
            actual = subprocess.check_output(["oc", "-n", meta["namespace"], "get", "secret", meta["name"],
                                              "-o", "jsonpath={" + field + "}"], text=True)
            assert actual == expected, (obj["kind"], meta["name"], field)
        return
    live = get(obj)
    for field in ("annotations", "labels"):
        for key, value in meta.get(field, {}).items():
            assert live["metadata"].get(field, {}).get(key) == value, (obj["kind"], field, key)
    for field in ("spec", "rules", "subjects", "roleRef"):
        if field not in obj:
            continue
        expected, actual = copy.deepcopy(obj[field]), copy.deepcopy(live.get(field))
        if obj["kind"] == "ServingRuntime" and field == "spec" and allow_pending_runtime:
            runtime = yaml.safe_load((ROOT / "versions.lock.yaml").read_text())["runtime"]
            old = runtime.get("deployedImageDigest", runtime["derivedImageDigest"])
            repository = runtime["derivedImageRepository"] + "@"
            if (actual["containers"][0]["image"] == repository + old and
                    expected["containers"][0]["image"] == repository + runtime["derivedImageDigest"] and
                    old != runtime["derivedImageDigest"]):
                actual["containers"][0]["image"] = expected["containers"][0]["image"]
                legacy = {"name": "RHOAI_CLUSTER_LOCAL", "value": "1"}
                if legacy not in expected["containers"][0]["env"]:
                    actual["containers"][0]["env"] = [entry for entry in actual["containers"][0]["env"] if entry != legacy]
                pending_image = True
        if obj["kind"] == "InferenceService":
            if actual["predictor"]["model"].get("name") == "":
                actual["predictor"]["model"].pop("name")
        if field == "subjects":
            for items in (expected, actual):
                for item in items:
                    if item["kind"] == "ServiceAccount":
                        item.setdefault("namespace", meta["namespace"])
        assert actual == expected, (obj["kind"], meta["name"], field)
    return pending_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-pending-runtime", action="store_true",
                        help="report only the recorded image/obsolete-guard transition as PENDING, not other drift")
    args = parser.parse_args()
    for path in ("runtime/template.yaml", "runtime/hardware-profile.yaml",
                 "deployment/inferenceservice.yaml", "deployment/authentication.yaml"):
        for obj in yaml.safe_load_all((ROOT / path).read_text()):
            pending = compare(obj, args.allow_pending_runtime)
            print("PENDING RUNTIME UPDATE" if pending else "MATCH", obj["kind"], obj["metadata"]["name"])


if __name__ == "__main__":
    main()
