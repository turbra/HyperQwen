#!/usr/bin/env python3
"""Wrap the project ServingRuntime in RHOAI's dashboard Template convention."""

from pathlib import Path
import sys

import yaml


HERE = Path(__file__).resolve().parent


def render():
    runtime = yaml.safe_load((HERE / "template.yaml").read_text())
    runtime["metadata"].pop("namespace", None)
    return {
        "apiVersion": "template.openshift.io/v1", "kind": "Template",
        "metadata": {"name": "hyperqwen-27b-runtime-template", "namespace": "redhat-ods-applications",
                     "labels": {"opendatahub.io/dashboard": "true"},
                     "annotations": {
                         "openshift.io/display-name": "HyperQwen 27B on RTX 3090",
                         "description": "HyperQwen single-GPU runtime with prepared target and DFlash2 artifacts",
                         "opendatahub.io/apiProtocol": "REST",
                         "opendatahub.io/model-type": '["generative"]',
                         "opendatahub.io/modelServingSupport": '["single"]',
                         "tags": "rhoai,kserve,servingruntime"}},
        "objects": [runtime],
    }


if __name__ == "__main__":
    yaml.safe_dump(render(), sys.stdout, sort_keys=False)
