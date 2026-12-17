# Deploy Qwen4-35B-A3B on OpenShift AI

Deploy Qwen4 on one unshared 24 GB RTX 3090 using RHOAI Standard model serving. The InferenceService and API model name are `qwen4-35b-a3b`. RHOAI creates the model's authenticated Route. Each client needs a token for the Qwen4 caller account.

## Release inputs

- The pinned Qwen4 runtime image is built from [HyperQwen PR #499 at `2a5254e`](https://github.com/syv-ai/HyperQwen/tree/2a5254ec179596ae89143306c3afa85212851473/qwen4). It verifies the mounted release, uses the RHOAI deployment name, and merges deployment arguments with the Qwen4 launcher defaults. The image includes the MTP vocabulary and offline tokenizer dependencies.
- A verified S4 release made from the [pinned RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53) with `--mtp quant --lm-head int8 --embed nvfp4 --dense int8`. The release root contains `manifest.json` and `target/`, including the converted MTP tensors, `ple-ngram.safetensors` and native tokenizer files. Use the **prepared manifest's SHA-256**, not the Hub revision.
- The claims in [storage.yaml](storage.yaml) reserve 120 GiB for preparation, 64 GiB for an independent read of the published release and 20 GiB for the serving compilation cache. Select a suitable project storage class if the cluster default cannot provision these claims. Place the serving cache where the GPU node can mount it. KServe also needs node ephemeral storage for a full copy of the release on every new pod.

If you need to prepare the weights or build the runtime, first [build and publish your release](#build-and-publish-your-own-release).

## Register the hardware profile and render the deployment

Run from the repository root using Bash. Set `APP_NAMESPACE` to the model project, `CATALOG_NAMESPACE` to the RHOAI applications namespace, and `CONNECTION` and `STORAGE_SERVICE_ACCOUNT` to the model's S4 connection and reader account. The image and S4 manifest digests are pinned in [release.env](release.env). The verified model files must be available through your S4 connection. For a different release, source a local copy of that file with the digests from your image push and verified S4 readback.

```bash
set -euo pipefail
source openshift/qwen4-35b-a3b/release.env
[[ "$IMAGE_SHA256" =~ ^[0-9a-f]{64}$ && "$MANIFEST_SHA256" =~ ^[0-9a-f]{64}$ ]]
out=$(mktemp -d)
oc -n "$CATALOG_NAMESPACE" apply -f openshift/qwen4-35b-a3b/runtime/hardware-profile.yaml
profile_version=$(oc -n "$CATALOG_NAMESPACE" get hardwareprofiles.infrastructure.opendatahub.io qwen4-35b-a3b-single-gpu -o jsonpath='{.metadata.resourceVersion}')
oc process --local -f openshift/qwen4-35b-a3b/runtime/dashboard-template.yaml \
  -p IMAGE_SHA256="$IMAGE_SHA256" -p MANIFEST_SHA256="$MANIFEST_SHA256" \
  -o jsonpath='{.items[0]}' > "$out/catalog.json"
oc process --local -f "$out/catalog.json" -o jsonpath='{.items[0]}' > "$out/runtime.json"
oc process --local -f openshift/qwen4-35b-a3b/deployment/inferenceservice-template.yaml \
  -p MANIFEST_SHA256="$MANIFEST_SHA256" \
  -p CONNECTION="$CONNECTION" -p STORAGE_SERVICE_ACCOUNT="$STORAGE_SERVICE_ACCOUNT" \
  -p HARDWARE_PROFILE_NAMESPACE="$CATALOG_NAMESPACE" \
  -p HARDWARE_PROFILE_RESOURCE_VERSION="$profile_version" \
  -o jsonpath='{.items[0]}' > "$out/inferenceservice.json"
```

The default image repository is `docker.io/barbicanboost/hyperqwen-rhoai`; override `RUNTIME_REPOSITORY` during catalog rendering for a mirror. Set `S4_PREFIX_BASE` during InferenceService rendering if the Qwen4 release uses a prefix other than `RedHatAI/HyperQwen`. Register the rendered catalog Template in the RHOAI applications namespace. The project runtime comes from that same Template.

```bash
oc -n "$APP_NAMESPACE" apply -f openshift/qwen4-35b-a3b/storage.yaml
oc -n "$CATALOG_NAMESPACE" apply -f "$out/catalog.json"
oc -n "$APP_NAMESPACE" apply -f "$out/runtime.json"
```

In the RHOAI dashboard, select **Qwen4-35B-A3B (single GPU)**. Its defaults match the tested predictor requests of 4 CPUs, 48 GiB of memory and one GPU. The deployment limits are 12 CPUs, 64 GiB and one GPU. The GPU must be unshared at the platform level.

## Create the deployment and grant client access

For a declarative deployment, create the stopped InferenceService, then create its model-scoped caller and a token for the first client. Set `CLIENT_NAME` to a lowercase DNS label such as `vllm-bench`. Kubernetes populates the token in the project's Secret named `<client-name>-qwen4-35b-a3b-sa`. Use the dashboard's token authentication settings to issue any additional client tokens.

```bash
oc -n "$APP_NAMESPACE" create -f "$out/inferenceservice.json"
model_uid=$(oc -n "$APP_NAMESPACE" get isvc qwen4-35b-a3b -o jsonpath='{.metadata.uid}')
oc process --local -f openshift/qwen4-35b-a3b/deployment/caller-template.yaml \
  -p APP_NAMESPACE="$APP_NAMESPACE" -p INFERENCESERVICE_UID="$model_uid" \
  -p CLIENT_NAME="$CLIENT_NAME" | oc -n "$APP_NAMESPACE" create -f -
```

If replacing a model, retain its release and cache for rollback. Stop that deployment in RHOAI and wait for its predictor pod to release the GPU. Start **Qwen4-35B-A3B** in the dashboard. Once ready, obtain its Route with `oc -n "$APP_NAMESPACE" get isvc qwen4-35b-a3b -o jsonpath='{.status.url}'`. Configure clients with that URL, model ID `qwen4-35b-a3b`, and their Qwen4 bearer token. Retire the previous deployment and its client credentials after validating Qwen4.

The initial deployment arguments set **49,152 tokens and four sequences**. The runtime selects native MTP with two speculative tokens and a 1,600,000,000-byte KV budget. Reasoning and tool calling use the upstream Qwen4 parsers. Run the [endpoint acceptance checks](../shared/validation/acceptance.py) against the authenticated Route:

```bash
(
  set +x
  export MODEL_NAME=qwen4-35b-a3b
  RHOAI_ENDPOINT=$(oc -n "$APP_NAMESPACE" get isvc "$MODEL_NAME" -o jsonpath='{.status.url}')
  export RHOAI_ENDPOINT
  IFS= read -r -s -p 'Qwen4 caller token: ' RHOAI_BEARER_TOKEN </dev/tty
  printf '\n'
  export RHOAI_BEARER_TOKEN
  python3 openshift/shared/validation/acceptance.py --access protected --context-length 49152 --near-limit
)
```

Confirm that user-workload Prometheus receives fresh `vllm:*` metrics, then repeat the endpoint checks after a scheduled pod replacement. If acceptance fails after cutover, stop Qwen4 in RHOAI and wait for its predictor pod to terminate. Restart the retained deployment, then point clients back to its Route with their original model ID and credentials.

## Configure clients for the 49,152-token window

Use the model ID `qwen4-35b-a3b` and the Qwen4 client token for each connection.

**Codex CLI.** Set these values in your existing `hyperqwen` profile and start a new session with `codex --profile hyperqwen`.

```toml
model = "qwen4-35b-a3b"
model_context_window = 49152
model_auto_compact_token_limit = 36864
model_reasoning_effort = "low"
```

**Open WebUI.** In **Workspace > Models**, edit the Qwen4 model, set **Context Compaction Threshold** to **36864** tokens, and save. Context compaction must be enabled and the site-wide cap must allow that threshold. This leaves 12,288 tokens between the threshold and the server limit.

## Build and publish your own release

To build another release, set `RUNTIME_TAG` to the destination registry, repository and tag. Build from the `openshift` context so the Qwen4 entrypoint can use the shared RHOAI argument adapter. The build checks the upstream archive hash and installs the pinned vLLM wheel and Qwen4 patch series. Run the launcher check before publishing.

```bash
podman build --layers --ignorefile openshift/qwen4-35b-a3b/image/Containerfile.containerignore \
  -f openshift/qwen4-35b-a3b/image/Containerfile -t "$RUNTIME_TAG" openshift
podman run --rm --network none --user 10001:0 --tmpfs /cache:mode=1777 \
  -v "$PWD/openshift/qwen4-35b-a3b/image/check_launcher.py:/tmp/check_launcher.py:ro,z" \
  --entrypoint /app/venv/bin/python "$RUNTIME_TAG" /tmp/check_launcher.py
podman push --digestfile image.digest "$RUNTIME_TAG"
```

Set `APP_NAMESPACE` to the model project. Provision the preparation and fresh-reader claims from [storage.yaml](storage.yaml) before conversion. If the cluster has no default storage class, set `spec.storageClassName` in a copy and use that copy for subsequent applies. The Jobs request no GPU. The converter uses the existing pinned preparation environment for PyTorch and safetensors. Set `QWEN4_SOURCE` to a HyperQwen checkout at [converter revision `43203f0`](https://github.com/syv-ai/HyperQwen/tree/43203f06faeb6166ac24b9f83979a084576a181d). This converter quantizes the gate and up projections of each MTP expert with a shared scale. Sealing and startup verify all 256 pairs. Set `CONNECTION` and `STORAGE_SERVICE_ACCOUNT` to the existing S4 connection and its service account. Provide the converter and release tools:

```bash
oc -n "$APP_NAMESPACE" apply -f openshift/qwen4-35b-a3b/storage.yaml
oc -n "$APP_NAMESPACE" create configmap qwen4-converter-43203f0 \
  --from-file=openshift/qwen4-35b-a3b/model/prepare.py --from-file="$QWEN4_SOURCE/qwen4/scripts/convert_q4.py"
oc -n "$APP_NAMESPACE" create configmap qwen4-release-tools-v3 \
  --from-file=openshift/qwen4-35b-a3b/image/release.py --from-file=openshift/shared/model/publish_s4.py \
  --from-file=openshift/shared/model/download_s4.py
oc -n "$APP_NAMESPACE" create -f openshift/qwen4-35b-a3b/model/preparation-job.yaml
oc -n "$APP_NAMESPACE" wait --for=condition=complete job/qwen4-convert --timeout=6h
oc process --local -f openshift/qwen4-35b-a3b/model/publication-template.yaml \
  -p CONNECTION="$CONNECTION" -p STORAGE_SERVICE_ACCOUNT="$STORAGE_SERVICE_ACCOUNT" | oc -n "$APP_NAMESPACE" create -f -
oc -n "$APP_NAMESPACE" wait --for=condition=complete job/qwen4-publish --timeout=4h
oc -n "$APP_NAMESPACE" logs job/qwen4-publish -c publish-s4
```

Set `MANIFEST_SHA256` to the digest printed after the manifest upload. Read the published model into the fresh-reader claim and compare every checksum with the manifest. Use a fresh empty workspace for a new release.

```bash
oc process --local -f openshift/qwen4-35b-a3b/model/fresh-reader-template.yaml \
  -p CONNECTION="$CONNECTION" -p STORAGE_SERVICE_ACCOUNT="$STORAGE_SERVICE_ACCOUNT" \
  -p MANIFEST_SHA256="$MANIFEST_SHA256" | oc -n "$APP_NAMESPACE" create -f -
oc -n "$APP_NAMESPACE" wait --for=condition=complete job/qwen4-fresh-read --timeout=2h
oc -n "$APP_NAMESPACE" logs job/qwen4-fresh-read -c verify
```
