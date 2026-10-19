# RHOAI dashboard login diagnosis

Read-only observations on 2026-10-19, approximately 16:35-17:03 UTC.

## Finding

The installed RHOAI operator is 3.5.1 (Succeeded). The dashboard application is running. The observed browser failure is in the
OAuth login path, not an unavailable dashboard pod:

- The dashboard pod is `3/3` Ready, with no restarts in its current 27-day pod.
- The Dashboard custom resource is Ready/AllDependentsHealthy; its Service has
  a ready endpoint. Gateway and HTTPRoute references are accepted/programmed.
- Legacy dashboard Routes return HTTP 301 to the canonical dashboard URL.
  The canonical root returns the expected HTTP 302 OAuth login redirect.
- An existing operator bearer credential returned HTTP 200 for both the
  canonical dashboard root and `/api/health` during this investigation. The root
  returned the Red Hat OpenShift AI HTML page; health returned JSON, not a login
  error page.

## Failure sequence

1. Around 16:25:50 and 16:26:21 UTC, both platform `kube-auth-proxy` replicas
   failed token-validation GETs to the OpenShift user API with `context canceled`.
   They treated the cookie sessions as invalid and removed them. A sign-out
   token-deletion request also timed out.
2. At 16:27:09 UTC, an OAuth callback ran for five seconds and failed. The auth
   proxy logged a canceled POST to the OAuth token endpoint. The gateway
   returned HTTP 403 with `ext_authz_error` to the browser.
3. The gateway logged 21 failed callbacks between 16:27:09 and 16:34:28 UTC,
   all carrying the same authorization code. Subsequent exchanges received
   HTTP 400 from the token endpoint. Repeatedly refreshing that callback did
   not start a fresh login flow.

This establishes failed API/OAuth requests followed by reuse of one failed or
consumed login code. Authorization codes are single-use under
[OAuth 2.0](https://www.rfc-editor.org/rfc/rfc6749#section-4.1.2); the logs do not
establish the exact reason for the token endpoint's later HTTP 400 responses.
The precise infrastructure cause of the initial timeouts is **not proved**. Other platform controllers also had recent API/probe/restart
warnings; those events alone do not establish CPU starvation or a HyperQwen
causal relationship.

## Current status and next check

During the check, both auth-proxy pods could reach the internal user API in
about 0.3 seconds (an unauthenticated HTTP 403 proves transport response, not
user authorization). The existing-credential dashboard path also worked.
This does not independently prove a new browser OAuth login succeeds.

The next non-mutating check is a fresh browser login from the canonical root
shown by the command below, preferably in a private window.

```bash
oc get dashboard.components.platform.opendatahub.io default-dashboard -o jsonpath='{.status.url}{"\n"}'
```

Do not reload the old `/oauth2/callback` URL. If a new code fails, correlate its timestamp with
sanitized auth-proxy and gateway errors before considering infrastructure work.

No deployment, gateway, authentication, routing, resource limits, or cookies
were changed by this investigation. No login code, cookie value, token value,
or private key is included in this report.
