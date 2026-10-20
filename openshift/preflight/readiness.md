# Deployment preflight

Observed on 2026-10-19. This qualifies the **preparation path**, not a live
HyperQwen deployment. The existing 9B service was not stopped or changed.

## Verified inputs and environment

- The checkout is `95ac251bc3b71017c883e83004cf4fb188d066a4`.
  `git ls-remote` returned the three model revisions in
  [`versions.lock.yaml`](../versions.lock.yaml); `skopeo inspect` returned its
  upstream image digest and `linux/amd64` platform. The image uses CUDA 13.0.3.
- RHOAI reports version 3.5.1 and Ready. The current InferenceService uses
  KServe Standard mode, one replica, and `Recreate` deployment strategy.
  [`current-9b.snapshot.yaml`](current-9b.snapshot.yaml) records its relevant
  non-secret spec, runtime, hardware profile, storage reference, authentication
  setting, and effective container arguments.
- The RTX 3090 has 24,576 MiB VRAM and driver 580.82.07; the upstream image
  documents driver 580 or newer for CUDA 13. The GPU node reports 19.5 CPU
  allocatable, about 124.6 GiB memory allocatable, and at inspection about
  51 GiB memory and 77 GiB filesystem space available. These are transient
  values, not reservations. The other workers had only about 4-5 GiB free RAM,
  so the CPU-only preparation Job must be scheduled on the high-memory node.
- The pinned Hub snapshots report approximately 18.14 GiB base target,
  0.92 GiB fast overlay, and 1.19 GiB DFlash2 drafter. The preparation workspace
  needs additional transient space; the published S4 artifact will contain only
  the self-contained fast target, drafter, and manifest.
- The current S4 connection exists and its storage initializer completed. A
  temporary CPU-only Job using that connection successfully wrote, read back,
  and deleted a small probe object. The Job was removed. No credential contents
  were read into this repository or printed. S4 free capacity/quota for the full
  artifact is not exposed by this check; Bead 3 must validate publication and a
  fresh read of the complete artifact.
- The current predictor and `kube-rbac-proxy` run in one pod. The proxy forwards
  to `http://localhost:8080`; the Service exposes proxy port 8443 rather than
  predictor port 8080. Authentication is enabled by the InferenceService
  annotation. The pod runs under `restricted-v2` with an assigned non-root UID.

## Required differences for HyperQwen

- HyperQwen requires a hardware profile and generated predictor with requests
  and limits for one `nvidia.com/gpu`, plus suitable CPU and memory allowances.
  An appropriately configured, unshared physical GPU must already be available.
  Requesting `nvidia.com/gpu: 1` does not independently guarantee physical GPU
  exclusivity when cluster-level sharing is enabled; the platform administrator
  is responsible for GPU allocation policy outside this repository.
- Stop any previous GPU workload through its normal lifecycle controls and wait
  for pod termination and GPU memory release before starting HyperQwen. Check
  for other GPU users without changing infrastructure configuration.
- A local container-auth file had a `docker.io` entry, but push permission had
  not been exercised at preflight. The runtime image was subsequently pushed
  and anonymously pulled by the cluster. The user approved continuing with a
  public runtime image, so no Docker Hub pull secret was added. Model weights
  remain in S4 and were not included in that image.
- The upstream preparation helpers do not pin all Hub downloads by revision,
  and upstream treats a missing DFlash2 drafter as optional. Beads 2 and 3 must
  enforce the revisions in the lock file and fail on an incomplete drafter.

## Cutover and rollback boundary

Registering the runtime template and hardware profile does not start a predictor.
Before cutover, stop the previous workload through its RHOAI/KServe control,
wait for its pod to disappear and GPU memory to be released, and confirm the
unshared-GPU prerequisite is satisfied. Then deploy the new predictor and inspect
generated mounts, containers, probes and resource requests. Keep
`Recreate`/stop-before-start behavior for replacement pods.

If loading, integrity, authentication, or lifecycle acceptance fails, stop the
HyperQwen predictor first and wait for GPU release. Resume the previously
accepted model only when its GPU prerequisites are satisfied, then verify its
authenticated endpoint and GPU memory. GPU Operator changes, node allocation
policies and infrastructure rollback are outside HyperQwen. Do not silently
lower the fixed HyperQwen profile to make an unsuccessful deployment appear
accepted.
