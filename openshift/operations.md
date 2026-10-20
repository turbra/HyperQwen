# Operate HyperQwen on OpenShift AI

Use this runbook after following the [deployment guide](README.md). Manage the
InferenceService and its ServingRuntime through RHOAI/KServe. Do not patch the
generated predictor Deployment, Service, Route or authentication container.

Commands assume Bash, an existing `oc` login and these environment values:

```bash
export APP_NAMESPACE=hyperqwen
export RHOAI_NAMESPACE=redhat-ods-applications
export MODEL_NAME=hyperqwen-27b
POD="$(oc -n "$APP_NAMESPACE" get pods \
  -l "serving.kserve.io/inferenceservice=$MODEL_NAME" \
  -o jsonpath='{.items[0].metadata.name}')"
export POD
```

Choose the Ready predictor if more than one pod is listed. Refresh `POD` after
replacement. Never save tokens or raw Secret/kubeconfig output with diagnostics.

## Understand the traffic paths

| Path | Destination and purpose |
|---|---|
| Client inference | RHOAI-managed HTTPS endpoint; bearer authentication and authorization |
| Native authentication proxy | Reference predictor Service port 8443 to the pod's named `https` proxy port; upstream `http://localhost:8080` |
| vLLM backend | `127.0.0.1:8080` inside the predictor pod; not a client endpoint |
| Model metrics | Metrics Service port 9090, targetPort 9090; metrics-only nginx forwards exact `GET /metrics` to localhost:8080 |

The backend and authentication proxy share a pod network namespace. The main
startup/readiness/liveness probes execute locally against `/health`; they are
not pod-IP HTTP probes. The metrics container has no GPU allocation. Its readiness
checks upstream metrics, while its TCP liveness check remains independent of
model loading.

Service ports, named targetPorts, pod listener ports and the external HTTPS port
are distinct. Inspect the actual resources rather than assuming every internal
endpoint uses 8443:

```bash
oc -n "$APP_NAMESPACE" get service "$MODEL_NAME-predictor" \
  -o jsonpath='{.spec.ports}{"\n"}'
oc -n "$APP_NAMESPACE" get service "$MODEL_NAME-metrics" \
  -o jsonpath='{.spec.ports}{"\n"}'
```

The metrics listener rejects inference paths, other methods, query strings and
encoded-path variants. It does not forward client credentials or request bodies.
Keep it internal; do not publish it as an alternative inference Route or widen
vLLM's listener to `0.0.0.0`. Do not add `VLLM_API_KEY` as a second authentication
mechanism.

## Change inference parameters

Use RHOAI's **Additional serving runtime arguments** and **Additional environment
variables**, not a modified launcher or generated Deployment. Red Hat documents
these as [per-deployment settings](https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/configuring_your_model-serving_platform/customizing-model-deployments_rhoai-admin).

1. Stop the model through **AI hub > Deployments** and wait for its GPU pod to exit.
2. Edit the deployment's configuration parameters. Enter one argument per line,
   preferably `--option=value`; keep a JSON object in one argument.
3. Save/redeploy the configuration, then start the model.
4. Verify propagation and functional behavior before accepting the change.

The runtime preserves its `single` launcher selector. Deployment arguments follow
it as an array, are validated against the pinned vLLM parser and take precedence
over launcher defaults without duplicate scalar flags. Partial speculative and
compilation JSON retains required unspecified defaults. Geometry-sensitive
settings feed the launcher before it derives cache and CUDA-graph sizes.

| Setting | Reference behavior / constraint |
|---|---|
| Context | `--max-model-len=32768`; preserve 32K for this deployment |
| Concurrent sequences | Four by default; supported overrides require a fit check |
| Tools/reasoning | Launcher supplies automatic tool choice, `qwen3_coder` tool parser and `qwen3` reasoning parser |
| Prefix caching / vision | Prefix caching enabled; language-only mode, vision disabled |
| KV pool | DFlash2 fast profile pins 5,583,457,484 bytes; `--gpu-memory-utilization` alone does not resize it |
| Cache override | `--kv-cache-memory-bytes` also updates dependent launcher calculations; it does not guarantee fit |
| Draft count / scheduling | Seven draft tokens by default; lookup drafting above seven requires synchronous scheduling; conflicting explicit async scheduling is rejected |
| Capture sizing | Derived from effective speculative/sequence settings; do not replace required compilation settings blindly |
| Recurrent-state dtype | Launcher defaults to FP16; `--mamba-ssm-cache-dtype=bfloat16` is a supported deployment override, not a built-in RHOAI default |

The [argument example](deployment/runtime-arguments.example.yaml) illustrates
transport, not a recommended tuning preset; it changes sequence/batch settings.
Do not apply it just to enable arguments. If BF16 is already configured, retain
that argument during unrelated updates. Its presence alone does not demonstrate
fused-kernel activation or correctness. Do not change dtype, batching, context or
speculation as a troubleshooting shortcut.

Host, port, model identity, verified target/tokenizer/drafter paths and single-GPU
parallelism are protected. Incompatible values fail before startup. Keep
`PREPARE=0`, `VERIFY=1` and the artifact pin intact. Use `model.args`, not a
shell-string `EXTRA_ARGS`; keep credentials in the existing managed configuration.

### Confirm effective arguments

Check the InferenceService, generated container arguments and actual engine
process; a value saved in the dashboard is not sufficient:

```bash
oc -n "$APP_NAMESPACE" get isvc "$MODEL_NAME" \
  -o jsonpath='{.spec.predictor.model.args}{"\n"}'
oc -n "$APP_NAMESPACE" get pod "$POD" \
  -o jsonpath='{.spec.containers[?(@.name=="kserve-container")].args}{"\n"}'
oc -n "$APP_NAMESPACE" exec "$POD" -c kserve-container -- \
  /app/venv/bin/python3.12 -c \
  'from pathlib import Path; print(Path("/proc/1/cmdline").read_bytes().replace(b"\0", b" ").decode())'
oc -n "$APP_NAMESPACE" logs "$POD" -c kserve-container --tail=150
```

Compare startup's effective engine configuration as well as argv. If PID 1 is a
launcher rather than the final engine, inspect its child process instead of
claiming propagation from that output. Review diagnostics locally; do not paste
unredacted logs containing environment details into source control.

`validation/check_live_config.py` is a strict comparison against the reference
manifests. Legitimate namespace, resource or deployment-argument changes can make
it fail; it is not a generic health check or a reason to overwrite your settings.

## Verify access boundaries

Discover the authoritative endpoint from `.status.url`, and obtain model caller
tokens through the existing [RHOAI token workflow](https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/deploying_models/making_inference_requests_to_deployed_models).
Use trusted CA configuration; do not disable TLS verification.

| Check | Required observation |
|---|---|
| Missing or invalid caller token | HTTP 401 or 403; no inference |
| Authorized caller | HTTP 200 and successful generation |
| Existing valid identity without model permission | HTTP 403; record unverified if no suitable test identity exists |
| Another pod connecting directly to backend port 8080 | Connection refused or otherwise unreachable, regardless of token |
| Metrics port | `GET /metrics` succeeds; inference requests and unsupported methods fail |
| Functional API | Model identity, chat, reasoning, streaming terminator and tool-call/result continuation work |
| Context handling | Oversized requests are rejected; a valid near-limit request succeeds |
| Pod replacement | The same security, metrics and functional observations hold after replacement |

Do not create credentials or change RBAC merely to make an acceptance test run.
The supplied `acceptance.py --access protected` covers part of this matrix and
expects exactly HTTP 401 on its negative-auth checks. Its optional `--near-limit`
adds a real approximately 30K-token inference request; it is not a benchmark and
can take longer than the short smoke checks. Use the deployment guide's silent
model-token entry example, adding `--near-limit` when performing this check.

For backend isolation, use an existing, separate client pod with Python 3. Set
`CLIENT_NAMESPACE` and `CLIENT_POD` to that client, not the predictor:

```bash
POD_IP="$(oc -n "$APP_NAMESPACE" get pod "$POD" -o jsonpath='{.status.podIP}')"
export POD_IP
oc -n "$CLIENT_NAMESPACE" exec -i "$CLIENT_POD" -- python3 - "$POD_IP" <<'PY'
import socket
import sys
try:
    with socket.create_connection((sys.argv[1], 8080), timeout=3):
        pass
except OSError:
    print("Direct backend unreachable")
else:
    raise SystemExit("FAIL: backend port 8080 is reachable")
PY
```

A failed connection is the required observation, but network policy may also cause
it; confirm the runtime still declares `HOST=127.0.0.1` and local probes pass.
Inspect reconciled Services/Routes to ensure they expose the authenticated path,
not an alternative backend endpoint. Do not launch a new diagnostic workload
without the normal authorization for that environment.

## Check model metrics

The runtime declares `prometheus.io/port: "9090"` and `prometheus.io/path: /metrics`
under `spec.annotations`. RHOAI creates the metrics Service and reconciles its
ServiceMonitor for the existing monitoring system. Do not create a parallel
ServiceMonitor, scrape token, RBAC grant or inference proxy to repair collection.

Trace the complete chain:

```bash
oc -n "$APP_NAMESPACE" get servingruntime "$MODEL_NAME" \
  -o jsonpath='{.spec.annotations}{"\n"}'
oc -n "$APP_NAMESPACE" get servicemonitor "$MODEL_NAME-metrics" -o yaml
oc -n "$APP_NAMESPACE" get service "$MODEL_NAME-metrics" -o yaml
oc -n "$APP_NAMESPACE" get endpointslices \
  -l "kubernetes.io/service-name=$MODEL_NAME-metrics" -o yaml
oc -n "$APP_NAMESPACE" logs "$POD" -c metrics-only --tail=50
```

The monitor's named port must match the selected Service port name, the Service
port/targetPort must resolve to 9090, and the ready endpoint must belong to the
current predictor pod. If a generated Service is missing, inspect runtime
annotations and controller reconciliation before considering new resources.

### Inspect the actual Prometheus targets

With existing monitoring permissions, identify a user-workload Prometheus pod:

```bash
export PROM_NAMESPACE=openshift-user-workload-monitoring
oc -n "$PROM_NAMESPACE" get pods -l app.kubernetes.io/name=prometheus
# Set PROM_POD to one of the actual Prometheus pods listed above.
oc -n "$PROM_NAMESPACE" exec "$PROM_POD" -c prometheus -- \
  curl --fail --silent --show-error --max-time 15 \
  'http://127.0.0.1:9090/api/v1/targets?state=active' \
  | python3 -c 'import json,os,sys; data=json.load(sys.stdin); name=os.environ["MODEL_NAME"]+"-metrics"; print(json.dumps([{k:t.get(k) for k in ("scrapeUrl","health","lastScrape","lastError")} for t in data["data"]["activeTargets"] if t.get("labels",{}).get("namespace")==os.environ["APP_NAMESPACE"] and t.get("labels",{}).get("service")==name], indent=2))'
```

Require a current target with `health: up`, a recent `lastScrape` and no error.
An empty list means **no matching active target**, not a scrape port inferred
from old samples or a Service manifest. In a replicated Prometheus deployment,
inspect the relevant replicas before declaring the target missing.

Check current sample timestamps separately:

```bash
oc -n "$PROM_NAMESPACE" exec "$PROM_POD" -c prometheus -- \
  curl --fail --silent --show-error --max-time 15 --get \
  --data-urlencode "query=timestamp(vllm:num_requests_running{namespace=\"$APP_NAMESPACE\",service=\"$MODEL_NAME-metrics\"})" \
  http://127.0.0.1:9090/api/v1/query
```

Require fresh `vllm:*` samples from the current pod/endpoint across successive
scrapes. Historical `up=1` or request counters in Grafana/Thanos do not establish
current collection. Hardware `DCGM_*` metrics use the GPU exporter's separate
scrape chain; pod replacement can create two historical series labelled GPU 0
because `exported_pod` changes while the physical GPU UUID remains the same.

### Check the metrics-only listener

For a local diagnostic tunnel, run this in a separate terminal and stop it with
Ctrl+C when finished:

```bash
oc -n "$APP_NAMESPACE" port-forward --address=127.0.0.1 \
  "service/$MODEL_NAME-metrics" 19090:9090
```

In another terminal, inspect response codes (curl is required locally):

```bash
curl --silent --show-error --output /dev/null --write-out '%{http_code}\n' \
  http://127.0.0.1:19090/metrics
curl --silent --show-error --output /dev/null --write-out '%{http_code}\n' \
  http://127.0.0.1:19090/v1/models
curl --silent --show-error --request POST --output /dev/null --write-out '%{http_code}\n' \
  http://127.0.0.1:19090/metrics
```

Expected codes are 200, 404 and 405 respectively. Successful `/metrics` access
must never be treated as proof that inference authentication works.

## Diagnose startup and resource failures

```bash
oc -n "$APP_NAMESPACE" describe isvc "$MODEL_NAME"
oc -n "$APP_NAMESPACE" describe pod "$POD"
oc -n "$APP_NAMESPACE" logs "$POD" -c storage-initializer --tail=100
oc -n "$APP_NAMESPACE" logs "$POD" -c kserve-container --tail=150
oc -n "$APP_NAMESPACE" logs "$POD" -c kube-rbac-proxy --tail=100
oc -n "$APP_NAMESPACE" exec "$POD" -c kserve-container -- \
  nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader
```

Confirm the init-container name from the pod before requesting its logs.
Use `logs --previous` for a restarted container when available. GPU usage varies
with loading and requests; a single idle reading is not a peak-memory fit check.
Model weights, drafter, KV pool, recurrent state and captured graphs share 24 GB.
Do not increase context, concurrency or cache allocation to repair a startup error.

| Symptom | Next check / correction |
|---|---|
| Pending pod | GPU ownership, requested resources, node selector, PVC binding/locality, quota and pod events; do not force a second GPU allocation |
| ImagePullBackOff | Exact digest availability, registry reachability and existing pull-secret configuration |
| Storage initialization failure | Connection/identity permissions, object prefix, CA trust and available ephemeral storage |
| Manifest/drafter verification failure | Correct release root, matching manifest pin, complete target/drafter and pinned source/tool compatibility; do not disable verification |
| Startup probes fail | Local listener, exec probe configuration and loading/compilation logs; do not expose the backend to make pod-IP probes work |
| Authenticated requests fail | Discover current Route, check caller permissions and native proxy logs; keep storage and caller identities separate |
| Metrics disappear | Runtime annotations, generated Service/monitor/EndpointSlice, metrics container and actual Prometheus target before changing architecture |
| Template removed warning | Restore/register the matching catalog Template; an existing running model does not prove the Template exists |
| Out-of-memory / cache errors | Inspect GPU and host memory, full effective settings and cache/PVC permissions; restore the known-good configuration rather than tuning blindly |

## Update, restart and roll back

These actions interrupt serving and require the normal change authorization.
A catalog Template update affects future selections; it does **not** update a
ServingRuntime already created for an existing model.

1. Retain the known-good desired runtime/deployment settings, image digests,
   model prefix/manifest, custom arguments and caller/storage identity references.
   Do not export raw Secrets or reuse historical lab snapshots as desired state.
2. Stop the model in RHOAI. Wait for the predictor pod to terminate and release
   the GPU before starting another model or changing its serving configuration.
3. For an update, verify the new immutable artifact/image before selecting it.
   Update the project ServingRuntime and its corresponding catalog Template
   through their existing source workflow; update the model deployment only when
   its args, storage or other settings need to change. Preserve native auth and
   the current deliberate overrides, including BF16 if configured.
4. Start one replica using Recreate. Confirm images, mounts, arguments, local
   probes, security matrix, fresh metrics and actual inference after replacement.
5. If acceptance fails, stop the replacement and wait for GPU release. Restore
   the retained known-good source settings and compatible image/artifact pair,
   then start and repeat acceptance. Do not delete the previous model artifact,
   caller identity or cache as part of an unrelated rollback.

The compilation cache may shorten warm starts; it does not contain the model
release. An empty cache can require recompilation, while each new pod may copy
prepared weights again through KServe. Test cold-cache recovery only in an
approved window using a separately provisioned cache; do not clear a working
cache or delete a PVC merely to run this check. Successful recovery must not
trigger Hub downloads or model preparation.
