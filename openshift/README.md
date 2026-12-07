# Deploy HyperQwen on OpenShift AI

Deploy Qwen3.8-27B through a dashboard-selectable custom ServingRuntime on
OpenShift AI. The reference configuration uses one RTX 3090 with 24 GB VRAM,
one replica, a 32,768-token context, DFlash2 speculative decoding, reasoning and
tool calling. Vision is disabled.

For a Qwen4-35B-A3B replacement, use the [Qwen4 deployment manifests](qwen4/README.md).

HyperQwen is a custom community runtime, not Red Hat's supported vLLM image.
RHOAI/KServe owns deployment, bearer-token authentication, routing and lifecycle.
The application consumes existing GPU, object-storage, registry and monitoring
services; it does not install or manage them.

For configuration changes, monitoring, troubleshooting and rollback, use the
[operations runbook](operations.md).

## 1. Check prerequisites

The reference deployment runs on RHOAI 3.5.1 in KServe **Standard** mode.
Other versions and GPUs require their own compatibility and functional checks.
See Red Hat's [custom runtime documentation](https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/configuring_your_model-serving_platform/configuring-model-servers_rhoai-admin).

Arrange the following before deploying:

- A working RHOAI model-serving platform and application project.
- An OpenShift AI administrator who can register the runtime and hardware profile;
  project permissions to manage Jobs, ConfigMaps, PVCs and the model deployment.
- One appropriately configured, unshared physical NVIDIA GPU available to the
  workload. Requesting `nvidia.com/gpu: 1` does not independently guarantee
  physical GPU exclusivity when cluster-level sharing is enabled. The platform
  administrator must provide exclusive capacity. GPU Operator configuration,
  node allocation policies, time-slicing and infrastructure rollback are managed
  outside HyperQwen, not as application installation steps.
- A compatible NVIDIA driver. The pinned image uses CUDA 13.0.3; the reference
  driver is 580.82.07. NVIDIA lists driver 580 or newer for CUDA 13.x, with
  [feature and PTX compatibility caveats](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
  Driver changes belong to the platform administrator.
- Private S3-compatible storage and an existing RHOAI connection. S4 is the
  reference storage service, not a separate model format. Preparation needs
  publication access; the serving identity needs read access. Configure endpoint,
  bucket, credentials and any private CA through the existing platform process.
- Registry access for the pinned runtime, metrics and storage-initializer images.
  Private mirrors need the normal project pull-secret configuration.
- Existing user-workload monitoring if model metrics are required.
- A Bash workstation with `oc`, Python 3 and PyYAML. Building images additionally
  requires Podman, sufficient local disk and push access to a registry.

### Resource planning

These are the checked-in allocations, not universal minimums or a fit guarantee:

| Component | Reference allocation |
|---|---|
| Inference container | Requests 4 CPU, 48 GiB RAM, one GPU; limits 12 CPU, 64 GiB RAM, one GPU |
| Metrics-only container | Requests 10m CPU and 16 MiB RAM; limits 100m CPU and 64 MiB RAM; no GPU |
| Compilation cache PVC | 20 GiB, ReadWriteOnce |
| Preparation workspace PVC | 50 GiB, ReadWriteOnce |
| Independent artifact-reader PVC | 30 GiB, ReadWriteOnce |
| Shared memory | Pod-local, memory-backed `/dev/shm`, up to 8 GiB |

Allow additional capacity for the RHOAI-managed authentication container, image
layers, KServe's model copy and temporary storage. Memory-backed shared memory
also consumes host/pod memory. Preparation retains downloads and working files;
size its workspace for peak usage, not just the final release. Its main step
requests 2 CPU/24 GiB RAM and limits 12 CPU/48 GiB RAM, without requesting a GPU.
The supplied preparation Jobs select GPU-labelled nodes for their host resources;
adapt that selector if another suitable node provides the required RAM/storage.

## 2. Customize working copies

Clone the [OpenShift-enabled fork](https://github.com/turbra/HyperQwen), rather
than an upstream-only Compose checkout, and enter its repository root. Run all
commands from there. Keep environment-specific files outside this checkout:

```bash
export APP_NAMESPACE=hyperqwen
export RHOAI_NAMESPACE=redhat-ods-applications
export MODEL_NAME=hyperqwen-27b
WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/hyperqwen-openshift.XXXXXX")"
export WORKDIR
cp -R openshift "$WORKDIR/openshift"
```

Set the namespace variables to existing projects in your environment. **These
variables affect commands, not YAML.** The manifests are reference configurations,
not parameterized templates; edit the working copies before applying anything.

| Input | Where it must agree |
|---|---|
| Application namespace | Project-scoped `metadata.namespace`, `model/kustomization.yaml` namespace, deployment/authentication, PVCs, Jobs and generated reader ConfigMap |
| RHOAI applications namespace | HardwareProfile, dashboard Template, deployment hardware-profile namespace annotation |
| Object-storage connection | Deployment connection annotation and `model.storage.key`; preparation/reader `envFrom.secretRef` |
| Predictor storage identity | Deployment and preparation/reader `serviceAccountName`; use the identity configured for your connection |
| Storage class and capacity | Compilation-cache, preparation-workspace and reader PVCs |
| Registry/image references | Runtime containers, preparation/verification Jobs and lock file when using mirrors or custom builds |
| Published model release | Lock file prefix/hash, runtime manifest hash, deployment storage path and connection-path annotation |

Keep `hyperqwen-27b` as the model name for the supplied acceptance tool. Keep
application resource references such as PVC names consistent if renaming them.
Do not copy a previous model's GPU, authentication or runtime arguments wholesale.

The predictor's storage identity is separate from the model caller identity.
Do not place credential values in YAML, shell history, logs or source control.
The publication scripts consume `AWS_S3_ENDPOINT`, `AWS_S3_BUCKET`,
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` from the existing connection Secret.
Ensure those keys and access permissions are available before starting a Job.

## 3. Acquire runtime images

[`versions.lock.yaml`](versions.lock.yaml) pins the upstream source/image,
derived inference image, metrics image, model revisions and prepared artifact.
The inference image preserves HyperQwen's patched stack and launcher. The small
nginx image exposes metrics only. **Neither image contains model weights or
credentials.**

Use the published digest-pinned images in the runtime manifest if your cluster
can pull them. No personal registry is required just to consume these public
images. A registry that your cluster can reach is required if you build or mirror
your own images; pin the resulting images by digest, not a mutable tag.

### Optional: build and publish your own images

Run from the repository root, using a registry/repository you control:

```bash
export IMAGE_REPOSITORY=registry.example.com/team/hyperqwen
export IMAGE_VERSION=my-release
podman build --platform linux/amd64 \
  --ignorefile openshift/image/.containerignore \
  -f openshift/image/Containerfile \
  -t "$IMAGE_REPOSITORY:runtime-$IMAGE_VERSION" .
podman build --platform linux/amd64 \
  --ignorefile openshift/image/.containerignore \
  -f openshift/image/metrics.Containerfile \
  -t "$IMAGE_REPOSITORY:metrics-$IMAGE_VERSION" .
podman push --digestfile "$WORKDIR/runtime.digest" \
  "$IMAGE_REPOSITORY:runtime-$IMAGE_VERSION"
podman push --digestfile "$WORKDIR/metrics.digest" \
  "$IMAGE_REPOSITORY:metrics-$IMAGE_VERSION"
```

Authenticate using the registry's normal credential store, not credentials in
these commands. Update your working runtime image references and lock records
with the repository plus the digest files. Review preparation and reader image
references separately: they are pinned explicitly in their Job manifests and
are not automatically updated by changing the serving image.

These build commands use the checked-in model/source/tool pins. Changing those
pins requires a compatible rebuilt runtime and a newly verified model release;
changing an object-storage location alone does not change model provenance.

The inference build validates patches, arbitrary-UID writable paths and argument
handling against the pinned vLLM parser. Do not replace the entrypoint with
`vllm serve`, request `anyuid`/privileged access or enable serving-time preparation.

## 4. Prepare and publish the model

### Required downloads

The preparation Job obtains all three pinned inputs automatically:

| Input repository | Purpose |
|---|---|
| `dbirks/Qwen3.8-27B-W4A16-AutoRound` | Quantized target base |
| `syvai/qwen3.8-27b-3090-fast-variant` | Fast target overlay used during preparation |
| `syvai/Qwen3.8-27B-DFlash2-W4A16` | Matching quantized DFlash2 drafter |

Use the independent revisions under `models` in the lock file, not repository
HEAD. Hub access is needed during preparation, not serving. Review the applicable
model licenses and any access requirements before downloading.

The published object-storage prefix must contain the complete prepared release:

```text
<release-prefix>/
├── target/       # prepared weights, tokenizer and chat template
├── drafter/      # compressed 4-bit DFlash2 model
└── manifest.json # source revisions, preparation settings and file checksums
```

Store the prepared target and drafter, not just the three raw download trees.
The release is S3-backed, not an OCI ModelCar; a private model-image registry is
not needed. Existing object-storage access controls protect the weights.

### Run preparation once

If you already have access to the exact verified release in the lock file,
confirm it with the independent reader below and skip preparation. Otherwise,
finish customizing `model/` in the working copy, including the connection,
workspace class/capacity and publication prefix base (`S4_PREFIX_BASE`).

**The next commands create resources and download/publish weights.** Use a fresh
workspace and an unused Job name. Inspect existing resources first; do not delete
a workspace or rerun a failed preparation blindly.

```bash
oc -n "$APP_NAMESPACE" get jobs,pvc
oc kustomize "$WORKDIR/openshift/model"
oc apply -k "$WORKDIR/openshift/model"
oc -n "$APP_NAMESPACE" wait --for=condition=complete \
  job/hyperqwen-prepare-release --timeout=21600s
oc -n "$APP_NAMESPACE" logs job/hyperqwen-prepare-release -c prepare
oc -n "$APP_NAMESPACE" logs job/hyperqwen-prepare-release -c publish-s4
```

The Job prepares on CPU, requires both components, removes preparation caches,
seals/verifies the release, then publishes files with `manifest.json` last.
The publisher refuses to overwrite a completed content-addressed release.
If the wait fails, inspect the failed container and events before taking action;
it is not permission to overwrite the artifact or erase the PVC.

Record the **actual** published prefix and manifest SHA-256. A new preparation
must not be assumed to reproduce an earlier digest. Update these working copies
before deploying:

1. `versions.lock.yaml`: `preparedArtifact.s4Prefix` and `manifestSha256`.
2. `runtime/template.yaml`: `EXPECTED_MANIFEST_SHA256`.
3. `deployment/inferenceservice.yaml`: `model.storage.path` and the connection-path
   annotation, with the release root rather than its `target/` subdirectory.

The cache-cleaning and publication-retry Jobs in `model/` are recovery artifacts,
not additional installation stages. Do not apply every YAML file in that directory.

### Verify from a fresh reader

Generate the reader from the working lock. Then edit the generated file's
namespace, connection/identity, storage class and any mirrored image references;
the renderer substitutes the artifact pin, **not** those environment settings.

```bash
python3 "$WORKDIR/openshift/model/render_fresh_reader.py" --suffix=-check \
  > "$WORKDIR/fresh-reader.yaml"
# Edit and review $WORKDIR/fresh-reader.yaml before applying it.
oc apply -f "$WORKDIR/fresh-reader.yaml"
oc -n "$APP_NAMESPACE" wait --for=condition=complete \
  job/hyperqwen-fresh-reader-check --timeout=7200s
oc -n "$APP_NAMESPACE" logs job/hyperqwen-fresh-reader-check -c verify
```

Require `artifact manifest and all model files: PASS`. The separate reader must
not depend on the preparation PVC or download cache. Keep the original workspace
until verification succeeds; manage completed Jobs/PVCs under your retention policy.

## 5. Register the runtime and provide project storage

Customize the cache PVC and hardware profile, then create them through the
appropriate project/platform administrator:

```bash
oc apply -f "$WORKDIR/openshift/runtime/cache-pvc.yaml"
oc apply -f "$WORKDIR/openshift/runtime/hardware-profile.yaml"
python3 "$WORKDIR/openshift/runtime/render_dashboard_template.py" \
  > "$WORKDIR/openshift/runtime/dashboard-template.yaml"
```

The renderer uses the reference RHOAI applications namespace. If yours differs,
edit the generated Template's `metadata.namespace` after rendering. Rendering
also removes the embedded runtime's project namespace intentionally.

Review the generated Template, then register it:

```bash
oc process --local -f "$WORKDIR/openshift/runtime/dashboard-template.yaml"
oc apply -f "$WORKDIR/openshift/runtime/dashboard-template.yaml"
oc -n "$RHOAI_NAMESPACE" get template hyperqwen-27b-runtime-template
oc -n "$APP_NAMESPACE" get pvc hyperqwen-compilation-cache
```

This applies the **catalog Template**, not an inference workload. Do not pipe
its processed output into `oc apply` for registration. Confirm the cache is
Bound, or that its `WaitForFirstConsumer` class can bind on the intended GPU node.
ReadWriteOnce/local volumes must be accessible from the selected serving node.

In **Settings > Model resources and operations > Serving runtimes**, confirm
**HyperQwen 27B** is enabled. Keep its Template name and the runtime's
`opendatahub.io/template-name` annotation consistent. Runtime selection is explicit,
not automatic. See the [RHOAI custom runtime procedure](https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/configuring_your_model-serving_platform/configuring-model-servers_rhoai-admin).

## 6. Deploy through the dashboard

This stage starts GPU serving. If another workload owns the GPU, stop it through
its normal lifecycle controls and wait until its pod has terminated and released
the device. Do not start two predictors or other GPU applications on this card.

In the model-deployment wizard, use these settings:

| Setting | Value |
|---|---|
| Project | Your application namespace |
| Deployment name | `hyperqwen-27b` for the supplied acceptance checks |
| Serving runtime | **HyperQwen 27B**, explicitly selected |
| Model location | Existing S3-compatible connection; path to the prepared release root |
| Hardware profile | The single-GPU profile provided above |
| Deployment mode/strategy | Standard, Recreate; one replica, no overlapping rollout |
| External access | Enable the external route if clients outside the cluster need it |
| Token authentication | Select **Require token authentication** |
| Additional runtime arguments | Leave defaults unless deliberately overriding a supported inference setting |

Use [`deployment/inferenceservice.yaml`](deployment/inferenceservice.yaml) to
review the expected source configuration, not as a second deployment to apply
after the wizard. If using the declarative deployment instead, customize its
references and [`authentication.yaml`](deployment/authentication.yaml) consistently
and manage that InferenceService as the single source of deployment settings.
Do not layer duplicate caller identities on a dashboard-managed deployment.

The launcher already supplies context, tool/reasoning parsers, prefix caching,
language-only mode and dependent DFlash2/cache/graph settings. RHOAI transports
your additional arguments; it does not select those model-specific defaults.
The runbook explains [supported overrides](operations.md#change-inference-parameters).

KServe copies the prepared release to `/mnt/models`. The runtime opens
`/mnt/models/target` and `/mnt/models/drafter`, with `PREPARE=0` and `VERIFY=1`.
A replacement pod may recopy weights from storage and recompile kernels, but it
must not fetch Hub models, requantize weights or modify the release.

## 7. Verify the deployment

Wait for RHOAI readiness and inspect generated resources without editing them:

```bash
oc -n "$APP_NAMESPACE" wait --for=condition=Ready \
  "inferenceservice/$MODEL_NAME" --timeout=1800s
oc -n "$APP_NAMESPACE" get pods \
  -l "serving.kserve.io/inferenceservice=$MODEL_NAME"
oc -n "$APP_NAMESPACE" get inferenceservice "$MODEL_NAME" \
  -o jsonpath='{.status.url}{"\n"}'
```

Initial loading/compilation can take several minutes. Main-container startup
probes allow up to 180 failures at 10-second intervals; readiness alone is not
inference acceptance. Check storage mounts, image pins, resources, model name
and the [security/metrics boundaries](operations.md#verify-access-boundaries).

Obtain the intended **model caller** token through RHOAI, not a privileged operator
OAuth token. Use a trusted TLS endpoint and suppress shell tracing. This subshell
keeps the token out of command arguments and releases its environment on exit:

```bash
(
  set -e
  set +x
  RHOAI_ENDPOINT="$(oc -n "$APP_NAMESPACE" get isvc "$MODEL_NAME" -o jsonpath='{.status.url}')"
  export RHOAI_ENDPOINT
  test -n "$RHOAI_ENDPOINT"
  IFS= read -r -s -p 'Model caller token: ' RHOAI_BEARER_TOKEN </dev/tty
  printf '\n'
  export RHOAI_BEARER_TOKEN
  python3 openshift/validation/acceptance.py --access protected
)
```

The tool checks fixed model identity, HTTP 401 for missing/invalid tokens, chat,
reasoning, tool-call continuation, streaming completion and oversized-context
rejection. It does not prove every authorization or network boundary; complete
the [runbook acceptance matrix](operations.md#verify-access-boundaries) as well.
For a renamed model or different response policy, review the tool's fixed
assertions before using it. A static manifest check is not proof of successful
inference or deployment portability.
