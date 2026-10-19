# HyperQwen RHOAI acceptance

Evidence is separated by the configuration and image actually tested. No
comparative performance testing is included.

## Current user-managed deployment, 2026-10-19

| Area | Result | Evidence |
|---|---|---|
| Exposure and authentication | Pass | Live InferenceService is `exposed`, token authentication is `true`, and the generated HTTPS Route uses re-encrypt TLS. Missing/invalid credentials return 401; the existing model-caller ServiceAccount token succeeds. |
| Caller identity | Pass | `hyperqwen-27b-sa`, model-scoped `get` Role/RoleBinding, and the existing service-account-token Secret were verified. Repository Secret declaration contains no token, CA, or other data. The caller identity is separate from the S4 predictor account. |
| Live API functionality | Pass on deployed image | The existing caller token passed model identity, ordinary chat, reasoning, tool call/result continuation, streaming completion, and oversized-context rejection through the external Route. |
| Source/configuration reconciliation | Pass, with explicit pending runtime release | `check_live_config.py` matched project ServingRuntime, hardware profile, InferenceService, caller ServiceAccount, RBAC, and Secret metadata/type. The desired image/obsolete-guard transition is now reported as PENDING with --allow-pending-runtime; unrelated drift still fails. System metadata, status, owner UIDs, and credential contents are not configuration to copy. |
| Controller ownership | Preserved | KServe owns the generated predictor Deployment/Service, auth proxy, and Route. No generated resource was manually patched. Internal HTTP port 8080 is not claimed to be separately authenticated by the external proxy. |
| Dashboard project runtime | Present | The project ServingRuntime exists and the model is Ready. This alone is not visual workflow proof. |
| Global dashboard Template | Not installed | The named custom OpenShift Template was absent. `runtime/dashboard-template.yaml` is now prepared and local processing/parity-tested in the repository, but was not registered. |
| Dashboard availability | Auth-path failure identified | The application is healthy and existing-bearer requests return 200. Failed OAuth/API requests and repeated reuse of one callback code explain the observed login failures. New browser OAuth login is not independently proven. See `dashboard-diagnosis.md`. |

## Deployment-argument repair

The source no longer rejects all additional arguments. It transports
`model.args` as an array, lets the real pinned vLLM parser define options and
arity, maps geometry-sensitive overrides into the launcher environment, and
merges final flags with deployment precedence. It preserves artifact verification
and rejects listener/identity/artifact/single-GPU conflicts. It does not evaluate
shell strings.

Final source validation ran 37 tests: 36 passed and one image-only test was
skipped locally. All 16 in-image tests passed, including that full native
parser/launcher check.

Source tests cover equals/two-token forms, aliases/underscore names, scalar and
repeatable flags, boolean inversion, negative values, JSON/dotted options,
whitespace/metacharacter boundaries, verification order, guarded failures, and
foreground termination. Image-build tests use the actual vLLM parser; only
build-time device-type discovery is mocked because the build host has no GPU.
This is not a GPU compatibility or resource-fit test.

The running image was not replaced. The repaired image was published as
`barbicanboost/hyperqwen-rhoai:95ac251-rhoai3-args` and anonymously verified. The
desired digest and observed live digest are separate in `versions.lock.yaml`.
Build evidence and source-byte hashes are in `runtime-image-build.yaml`. No live model-argument rollout, pod replacement, or new-image GPU
load is claimed by these source/build checks.

## Earlier deployment evidence retained

The following checks were performed earlier on the same prepared model and
configuration family, not rerun against a new repair image:

- The content-addressed S4 release
  `sha256-b4c7a35addf280b8740dd3a4f65994c0f13eb603bf47757a71e48f562c63f054`
  passed an independent fresh-reader Job, file checksums, serving manifest
  checks, and configured target/quantized DFlash2 verification.
- One GPU/replica, 20 GiB cache PVC, and 8 GiB memory-backed shared memory were
  generated correctly. Idle GPU usage was about 22,760 MiB, leaving little
  transient headroom.
- A valid 30,017-token prompt succeeded; an over-32,768-token request was rejected.
- Empty-cache and persistent-cache replacement pods started without Hub downloads
  or serving-time model preparation. New pods still copy prepared weights from S4.
- KServe stop released the GPU. Shutdown logs included a forced EngineCore kill
  and one leaked-semaphore warning; clean shutdown was not established without
  qualification.
- S4-backed delivery was accepted instead of an OCI ModelCar on 2026-10-19.
  The public runtime image contains no weights.

The superseded S4 release
`sha256-e10823613efcde360c6f8e519a0c6f9b6730451cc335d06e2a50d9dcd22b2fc7`
contains preparation-cache lock files omitted by KServe's initializer. It is not
selected. It and retained preparation/fresh-reader PVCs were not deleted.

## Release checks still required

After a separately authorized live image update, verify effective generated
argv for deployment-supplied arguments, GPU load/resource fit, readiness,
functional inference, pod replacement/cache behavior, shutdown, and dashboard
visual selection. Do not infer those results from a successful image build.

## Client credential handling

Client applications are outside this runtime's acceptance scope. Before using
reusable credentials, verify that clients exclude tokens from logs, results,
streamed events, and downloads. Runtime authentication checks do not establish
safe client-side credential handling.
