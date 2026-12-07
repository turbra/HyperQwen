# Deploy Qwen4-35B-A3B on OpenShift AI

Deploy Qwen4 on one unshared 24 GB RTX 3090 using RHOAI Standard model serving. The InferenceService and API model name are `qwen4-35b-a3b`. RHOAI creates the model's authenticated Route. Each client needs a token for the Qwen4 caller account.

## Release inputs

- A published Qwen4 runtime image built from [HyperQwen PR #499 at `2a5254e`](https://github.com/syv-ai/HyperQwen/tree/2a5254ec179596ae89143306c3afa85212851473/qwen4). Its entrypoint must verify the mounted release against `EXPECTED_MANIFEST_SHA256`, use `SERVED_MODEL_NAME`, and merge RHOAI `model.args` with the Qwen4 launcher defaults. The upstream script alone hard-codes the served name. The image must run under an arbitrary UID, supply the probe interpreter at `/app/venv/bin/python3.12`, and provide the Qwen4 MTP vocabulary and offline tokenizer dependencies.
- A verified S4 release made from the [pinned RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) with `--mtp quant --lm-head int8 --embed nvfp4 --dense int8`. The release root contains `manifest.json` and `target/`, including the converted MTP tensors, `ple-ngram.safetensors` and native tokenizer files. Use the **prepared manifest's SHA-256**, not the Hub revision. The 27B preparation and verification Jobs expect a separate DFlash2 drafter and cannot produce this release.
- The claims in [storage.yaml](storage.yaml) reserve 120 GiB for preparation, 64 GiB for an independent read of the published release and 20 GiB for the serving compilation cache. Select a suitable project storage class if the cluster default cannot provision these claims. Place the serving cache where the GPU node can mount it. KServe also needs node ephemeral storage for a full copy of the release on every new pod.

## Build and publish a release

To build another release, set `RUNTIME_TAG` to the destination registry, repository and tag. Build from the `openshift` context so the Qwen4 entrypoint can use the shared RHOAI argument adapter. The build checks the upstream archive hash and installs the pinned vLLM wheel and Qwen4 patch series. Run the launcher check before publishing.

```bash
podman build --layers --ignorefile openshift/qwen4/image/Containerfile.containerignore \
  -f openshift/qwen4/image/Containerfile -t "$RUNTIME_TAG" openshift
podman run --rm --network none --user 10001:0 --tmpfs /cache:mode=1777 \
  -v "$PWD/openshift/qwen4/image/check_launcher.py:/tmp/check_launcher.py:ro,z" \
  --entrypoint /app/venv/bin/python "$RUNTIME_TAG" /tmp/check_launcher.py
podman push --digestfile image.digest "$RUNTIME_TAG"
```

Provision the preparation and fresh-reader claims from [storage.yaml](storage.yaml) before conversion. If the cluster has no default storage class, set `spec.storageClassName` in a copy and use that copy for subsequent applies. The Jobs request no GPU. The converter uses the existing pinned preparation environment for PyTorch and safetensors. Set `QWEN4_SOURCE` to a checkout of the pinned PR revision. Set `CONNECTION` and `STORAGE_SERVICE_ACCOUNT` to the existing S4 connection and its service account. Provide the converter and release tools:

```bash
oc -n "$APP_NAMESPACE" create configmap qwen4-converter-2a5254e \
  --from-file=openshift/qwen4/prepare.py --from-file="$QWEN4_SOURCE/qwen4/scripts/convert_q4.py"
oc -n "$APP_NAMESPACE" create configmap qwen4-release-tools-v2 \
  --from-file=openshift/qwen4/image/release.py --from-file=openshift/model/publish_s4.py \
  --from-file=openshift/model/download_s4.py
oc -n "$APP_NAMESPACE" create -f openshift/qwen4/preparation-job.yaml
oc -n "$APP_NAMESPACE" wait --for=condition=complete job/qwen4-convert --timeout=6h
oc process --local -f openshift/qwen4/publication-template.yaml \
  -p CONNECTION="$CONNECTION" -p STORAGE_SERVICE_ACCOUNT="$STORAGE_SERVICE_ACCOUNT" | oc -n "$APP_NAMESPACE" create -f -
oc -n "$APP_NAMESPACE" wait --for=condition=complete job/qwen4-publish --timeout=4h
oc -n "$APP_NAMESPACE" logs job/qwen4-publish -c publish-s4
```

Set `MANIFEST_SHA256` to the digest printed after the manifest upload. Read the published model into the fresh-reader claim and compare every checksum with the manifest. Use a fresh empty workspace for a new release.

```bash
oc process --local -f openshift/qwen4/fresh-reader-template.yaml \
  -p CONNECTION="$CONNECTION" -p STORAGE_SERVICE_ACCOUNT="$STORAGE_SERVICE_ACCOUNT" \
  -p MANIFEST_SHA256="$MANIFEST_SHA256" | oc -n "$APP_NAMESPACE" create -f -
oc -n "$APP_NAMESPACE" wait --for=condition=complete job/qwen4-fresh-read --timeout=2h
oc -n "$APP_NAMESPACE" logs job/qwen4-fresh-read -c verify
```

## Register the hardware profile and render the deployment

Run from the repository root using Bash. Set `APP_NAMESPACE` to the model project, `CATALOG_NAMESPACE` to the RHOAI applications namespace, and `CONNECTION` and `STORAGE_SERVICE_ACCOUNT` to the model's S4 connection and reader account. The image and S4 manifest digests are pinned in [release.env](release.env). The verified model files must be available through your S4 connection. For a different release, use the digests from its image push and verified S4 readback.

```bash
set -euo pipefail
source openshift/qwen4/release.env
[[ "$IMAGE_SHA256" =~ ^[0-9a-f]{64}$ && "$MANIFEST_SHA256" =~ ^[0-9a-f]{64}$ ]]
out=$(mktemp -d)
oc -n "$CATALOG_NAMESPACE" apply -f openshift/qwen4/hardware-profile.yaml
profile_version=$(oc -n "$CATALOG_NAMESPACE" get hardwareprofiles.infrastructure.opendatahub.io qwen4-35b-a3b-single-gpu -o jsonpath='{.metadata.resourceVersion}')
oc process --local -f openshift/qwen4/dashboard-template.yaml \
  -p IMAGE_SHA256="$IMAGE_SHA256" -p MANIFEST_SHA256="$MANIFEST_SHA256" \
  -o jsonpath='{.items[0]}' > "$out/catalog.json"
oc process --local -f "$out/catalog.json" -o jsonpath='{.items[0]}' > "$out/runtime.json"
oc process --local -f openshift/qwen4/inferenceservice-template.yaml \
  -p MANIFEST_SHA256="$MANIFEST_SHA256" \
  -p CONNECTION="$CONNECTION" -p STORAGE_SERVICE_ACCOUNT="$STORAGE_SERVICE_ACCOUNT" \
  -p HARDWARE_PROFILE_NAMESPACE="$CATALOG_NAMESPACE" \
  -p HARDWARE_PROFILE_RESOURCE_VERSION="$profile_version" \
  -o jsonpath='{.items[0]}' > "$out/inferenceservice.json"
```

The default image repository is `docker.io/barbicanboost/hyperqwen-rhoai`; override `RUNTIME_REPOSITORY` during catalog rendering for a mirror. Set `S4_PREFIX_BASE` during InferenceService rendering if the Qwen4 release uses a prefix other than `RedHatAI/HyperQwen`. Register the rendered catalog Template in the RHOAI applications namespace. The project runtime comes from that same Template.

```bash
oc -n "$APP_NAMESPACE" apply -f openshift/qwen4/storage.yaml
oc -n "$CATALOG_NAMESPACE" apply -f "$out/catalog.json"
oc -n "$APP_NAMESPACE" apply -f "$out/runtime.json"
```

In the RHOAI dashboard, select **Qwen4-35B-A3B (single GPU)**. Its defaults match the tested predictor requests of 4 CPUs, 48 GiB of memory and one GPU. The deployment limits are 12 CPUs, 64 GiB and one GPU. The GPU must be unshared at the platform level.

## Create the deployment and grant client access

For a declarative deployment, create the stopped InferenceService, then create its model-scoped caller and a token for the first client. Set `CLIENT_NAME` to a lowercase DNS label such as `vllm-bench`. Kubernetes populates the token in the project's Secret named `<client-name>-qwen4-35b-a3b-sa`. Use the dashboard's token authentication settings to issue any additional client tokens.

```bash
oc -n "$APP_NAMESPACE" create -f "$out/inferenceservice.json"
model_uid=$(oc -n "$APP_NAMESPACE" get isvc qwen4-35b-a3b -o jsonpath='{.metadata.uid}')
oc process --local -f openshift/qwen4/caller-template.yaml \
  -p APP_NAMESPACE="$APP_NAMESPACE" -p INFERENCESERVICE_UID="$model_uid" \
  -p CLIENT_NAME="$CLIENT_NAME" | oc -n "$APP_NAMESPACE" create -f -
```

If replacing a model, retain its release and cache for rollback. Stop that deployment in RHOAI and wait for its predictor pod to release the GPU. Start **Qwen4-35B-A3B** in the dashboard. Once ready, obtain its Route with `oc -n "$APP_NAMESPACE" get isvc qwen4-35b-a3b -o jsonpath='{.status.url}'`. Configure clients with that URL, model ID `qwen4-35b-a3b`, and their Qwen4 bearer token. Retire the previous deployment and its client credentials after validating Qwen4.

The initial deployment arguments set **49,152 tokens and four sequences**. The runtime selects native MTP with two speculative tokens and a 1,600,000,000-byte KV budget. Reasoning and tool calling use the upstream Qwen4 parsers. Run the [endpoint acceptance checks](../validation/acceptance.py) with `MODEL_NAME=qwen4-35b-a3b` and `--context-length 49152 --near-limit`. Test authenticated generation, streaming, tool-result continuation, overlapping long prompts, token rejection, fresh metrics and a cold start. If acceptance fails, stop Qwen4 and restart the previous deployment using the [rollback procedure](../operations.md#update-restart-and-roll-back).
