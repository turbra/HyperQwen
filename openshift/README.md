# HyperQwen on OpenShift AI

One Qwen3.8-27B replica replaces the stopped Qwen3.5-9B service on the RTX 3090.
RHOAI/KServe manages the predictor, exposed HTTPS Route, token authentication,
resources, and lifecycle. Do not edit its generated Deployment, Service, or
Route. The user's live token-authenticated configuration is the deployment
reference, not the earlier cluster-local configuration.

## Configuration layout

| Path | Purpose |
|---|---|
| `deployment/inferenceservice.yaml` | Current exposed, token-authenticated model deployment; one GPU/replica, `Recreate` |
| `deployment/authentication.yaml` | Model caller ServiceAccount, model-scoped RBAC, and token Secret declaration without data |
| `runtime/template.yaml` | Desired repaired ServingRuntime; live settings preserved except the pending image/legacy-guard transition |
| `runtime/dashboard-template.yaml` | OpenShift Template for dashboard runtime registration; prepared in the repository, not installed |
| `runtime/hardware-profile.yaml` | Dedicated single-GPU hardware profile |
| `runtime/cache-pvc.yaml` | Writable compilation-cache PVC |
| `gpu/` | Node-specific exclusive-GPU configuration and rollback instructions |
| `model/` | One-time preparation/publication Jobs, workspace PVC, fresh-reader validation, and their scripts |
| `image/` | Derived-image build, exact upstream integration patches, argument adapter, and tests |
| `versions.lock.yaml` | Immutable upstream/model/artifact pins, desired repair image, and observed live image |
| `preflight/` | Historical 9B configuration and resource evidence, not manifests to reapply |
| `validation/` | Acceptance tools, current evidence, and remaining release boundaries |

The existing `s4-test-bucket` connection and `s4-test-bucket-sa` are prerequisites,
not new credentials created by this deployment. The predictor uses that account
to read the prepared model. `hyperqwen-27b-sa` is a separate **caller identity**:
its Role permits `get` on this model only. Kubernetes populates its declared
service-account-token Secret. Never export token, S4 credential, or TLS Secret
data into this repository.

## Authentication and routing

The InferenceService declares:

```yaml
metadata:
  labels:
    networking.kserve.io/visibility: exposed
  annotations:
    security.opendatahub.io/enable-auth: "true"
```

RHOAI generates a re-encrypt HTTPS Route and routes its Service through the
controller-managed `kube-rbac-proxy` on port 8443. HyperQwen listens on HTTP port
8080. The current runtime uses pod-IP `/health` probes on that port. These
manifests preserve that live configuration; they do not claim that direct pod
port 8080 is a separate authentication boundary.

Discover the external endpoint instead of hard-coding a cluster hostname:

```bash
oc -n vllm get inferenceservice hyperqwen-27b -o jsonpath='{.status.url}{"\n"}'
```

The currently deployed image still requires `RHOAI_CLUSTER_LOCAL=1`, despite the
user's now-exposed deployment. This is a legacy image guard, not a reliable
description of network exposure. The repaired image does not require it, and
the desired manifest removes it. RHOAI's metadata
and generated routing own the authentication policy.

## Model artifact

`versions.lock.yaml` independently pins the target base, 3090 fast overlay,
quantized DFlash2 drafter, and source revision. The private S4 release contains:

```text
target/
drafter/
manifest.json
```

The public runtime image contains no weights or credentials. Each replacement
pod copies the immutable prepared release through KServe's S4 initializer. It
does not fetch Hub weights or prepare/quantize models during serving. The
S4-backed delivery was accepted instead of an OCI ModelCar on 2026-10-19.

The entrypoint requires `PREPARE=0` and `VERIFY=1`. It verifies the manifest pin,
every model file, configured target/drafter paths, and upstream installation
checks before invoking the single-user launcher. `/mnt/models` is read-only;
compilation uses `/cache` and a memory-backed `/dev/shm`.

## Deployment-supplied parameters

[RHOAI deployment customization](https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/configuring_your_model-serving_platform/customizing-model-deployments_rhoai-admin)
provides **Additional serving runtime arguments**, which maps to
`spec.predictor.model.args`. Its **Additional environment variables** maps to
`spec.predictor.model.env`. Ordinary tuning belongs there, not in a manually
patched generated Deployment. See the optional
[`runtime-arguments.example.yaml`](deployment/runtime-arguments.example.yaml).

The repaired image source accepts deployment arguments after the runtime's
`single` selector. It validates them against the pinned vLLM parser, applies
deployment-over-launcher precedence, preserves argument boundaries, and
removes replaced scalar defaults. JSON values remain single arguments; dotted
JSON options retain vLLM's native merge behavior. Context, sequence count,
prefix caching, and draft-count overrides reach the launcher before it derives
cache geometry. vLLM is finally `exec`'d in the foreground.

Port, host, served identity, verified model/tokenizer/drafter paths, and one-GPU
parallelism remain protected. Conflicting values fail explicitly. Inline API/Hub
credentials and alternate config files are not accepted; use managed Secrets
and the declared model artifact. Use `model.args`, not the shell-string
`EXTRA_ARGS` environment variable. A valid argument is not proof that a larger
configuration fits the GPU; resource-sensitive changes still need load checks.

**The repair image is published but not installed in the live deployment.**
The desired runtime manifest pins the repaired image; `deployedImageDigest` and
the validation snapshot record the unchanged live image. Image build/release
evidence is in
[`validation/acceptance-checklist.md`](validation/acceptance-checklist.md).
Do not expect dashboard arguments to work on the old image before a runtime
rollout.

## Build and validate

Run from the repository root:

```bash
for d in image model runtime deployment; do
  python3 -m unittest discover -s "openshift/$d" -p 'test_*.py' -v || break
done
podman build --platform linux/amd64 \
  --ignorefile openshift/image/.containerignore \
  -f openshift/image/Containerfile -t localhost/hyperqwen-rhoai:dev .
python3 openshift/validation/check_live_config.py --allow-pending-runtime
```

The comparison reports the recorded image/obsolete-guard change as **PENDING**,
not a match. All other differences still fail. Without this option, comparison
is strict and fails until the desired runtime has been installed.

The build checks patches, shell syntax, arbitrary-UID cache access, the argument
adapter against the real pinned vLLM parser, and foreground argument transport.
The source tests also simulate entrypoint-to-launcher-to-final-process behavior
without a GPU, model weights, or network. These tests are not a live rollout or
GPU resource-fit proof.

The dashboard Template follows the existing RHOAI vLLM Template conventions.
Regenerate it after changing the project runtime, then validate its local
processing without registering it:

```bash
python3 openshift/runtime/render_dashboard_template.py > openshift/runtime/dashboard-template.yaml
oc process --local -f openshift/runtime/dashboard-template.yaml
```

The custom global Template was absent during inspection. It is not claimed to
be installed or visually selectable. Its embedded runtime needs the declared
cache PVC and prepared artifact available in the chosen project.

## Functional checks

Use an existing authorized credential without saving it in a file. This example
uses the current operator login; client applications should use the intended
model-caller identity managed through RHOAI.

```bash
export RHOAI_ENDPOINT="$(oc -n vllm get isvc hyperqwen-27b -o jsonpath='{.status.url}')"
export RHOAI_BEARER_TOKEN="$(oc whoami -t)"
python3 openshift/validation/acceptance.py --access protected
unset RHOAI_BEARER_TOKEN RHOAI_ENDPOINT
```

[`validation/acceptance-checklist.md`](validation/acceptance-checklist.md) separates
current configuration checks, historical GPU tests, candidate-image tests, and
unperformed rollout checks. The original 9B runtime/artifacts remain unchanged
for rollback; never run both GPU predictors simultaneously.
