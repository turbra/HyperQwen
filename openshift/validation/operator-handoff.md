# HyperQwen operator handoff, 2026-10-19

- Next executable Bead: `hq-3pj.4` for dashboard registration and `hq-3pj.6` for live runtime acceptance, only under a subsequent live-change request. `hq-3pj.7` remains dependent closeout.
- Why it is next: Repository/configuration reconciliation, source/image argument repair, and read-only dashboard diagnosis do not install a new ServingRuntime image or register the missing global dashboard Template.
- Exact command/resume: `python3 openshift/validation/check_live_config.py --allow-pending-runtime` and `bd --sandbox --dolt-auto-commit=off show hq-3pj.6` before considering any live change.
- Execution prompt: Preserve the user's exposed, token-authenticated InferenceService and caller identity. Source configuration is under openshift/. After explicit live-change authority, update the ServingRuntime through RHOAI/KServe, register its OpenShift Template, and verify supplied model.args, readiness, functional inference, resource fit, lifecycle, and dashboard selection. Never patch generated Deployments, Services or Routes.
- What must NOT run yet: No live image rollout, Template registration, controller/global configuration change, dashboard restart, or 9B GPU restart as part of this repository-repair/read-only investigation handoff.
- Commit/push status: Source publication is authorized; verify the branch commit against origin/main. Local Beads interactions and database contents are excluded from source publication. The repair image was published as docker.io/barbicanboost/hyperqwen-rhoai:95ac251-rhoai3-args, with its digest in versions.lock.yaml; it contains code only, not weights or credentials. The live image was not changed.
- Validation status: The live external model endpoint passes caller-token functionality and rejects missing/invalid tokens. Configuration comparison, source tests, manifest parsing/rendering/dry-run, targeted shellcheck, and image parser/process tests have separate evidence in acceptance-checklist.md. No new-image GPU rollout or browser OAuth login is claimed.
- Escalation rule: Stop any live action without a specific live-change request; preserve the user's auth/exposure. Treat initial dashboard API/OAuth timeout origin as unresolved, not a reason to restart healthy components without diagnosis.
- Stopped operation: Apply the repaired runtime image and register its dashboard Template for live acceptance.
- Stop scope: execution-path
- Continuation disposition: material-decision
- Already-authorized next action: none
- Authority delta required: A live-change request to update the ServingRuntime image and register the dashboard Template, followed by GPU/functional/lifecycle/dashboard acceptance; the current task leaves the live deployment unchanged.
