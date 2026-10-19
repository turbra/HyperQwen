#!/usr/bin/env python3
"""Apply narrowly scoped RHOAI integration changes to the pinned upstream tree."""

import os
from pathlib import Path


def replace_once(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise SystemExit(f"pinned upstream source mismatch: {path}: {old[:70]!r}")
    path.write_text(source.replace(old, new))


root = Path(os.environ.get("RHOAI_PATCH_ROOT", "/app"))

replace_once(
    root / "docker/entrypoint.sh",
    '    if [ "${PREPARE:-1}" != "0" ]; then',
    '''    if [ "${RHOAI_DEPLOYMENT:-0}" = 1 ]; then
      [ "$cmd" = single ] && [ "${PREPARE:-}" = 0 ] && [ "${VERIFY:-}" = 1 ] &&
        [ "${SPEC:-}" = dflash2 ] &&
        [ "${HOST:-}" = 0.0.0.0 ] && [ -z "${VLLM_API_KEY:-}" ] &&
        [ ! -s api_key.txt ] &&
        [ "${PORT:-}" = 8080 ] && [ -n "${SERVED_MODEL_NAME:-}" ] &&
        [ -z "${EXTRA_ARGS:-}" ] || {
          echo "entrypoint: invalid RHOAI mode; use model.args, not EXTRA_ARGS" >&2
          exit 1
        }
    fi
    if [ "${PREPARE:-1}" != "0" ]; then''',
)

replace_once(
    root / "docker/entrypoint.sh",
    '    if [ "$cmd" = single ]; then exec bash single-user/start_qwen.sh "$@"; else exec bash batch/start_qwen.sh "$@"; fi ;;',
    '''    if [ "$cmd" = single ] && [ "${RHOAI_DEPLOYMENT:-0}" = 1 ]; then
      exec /app/venv/bin/python /app/rhoai/runtime_args.py launch "$@"
    elif [ "$cmd" = single ]; then exec bash single-user/start_qwen.sh "$@"
    else exec bash batch/start_qwen.sh "$@"; fi ;;''',
)

replace_once(
    root / "launcher_common.sh",
    'qwen_exec() {\n  if [ "${PRINT_ARGV:-0}" = 1 ]; then',
    '''qwen_exec() {
  if [ "${RHOAI_DEPLOYMENT:-0}" = 1 ]; then
    exec "$REPO/venv/bin/python" "$REPO/rhoai/runtime_args.py" exec "$@"
  fi
  if [ "${PRINT_ARGV:-0}" = 1 ]; then''',
)

replace_once(
    root / "docker/entrypoint.sh",
    '      export MODEL\n    fi\n    if [ "${VERIFY:-1}" != "0" ]; then',
    '''      export MODEL
    fi
    if [ "${RHOAI_DEPLOYMENT:-0}" = 1 ]; then
      /app/venv/bin/python /app/rhoai/artifact_manifest.py verify \\
        --root "${ARTIFACT_ROOT:-/mnt/models}" --lock /app/rhoai/versions.lock.yaml \\
        --expected-sha256 "${EXPECTED_MANIFEST_SHA256:-}" \\
        --model "${MODEL:-}" --draft "${DRAFT:-}"
    fi
    if [ "${VERIFY:-1}" != "0" ]; then''',
)

replace_once(
    root / "single-user/start_qwen.sh",
    "  --served-model-name qwen3.8-27b \\\n",
    '  --served-model-name "${SERVED_MODEL_NAME:-qwen3.8-27b}" \\\n',
)

replace_once(
    root / "verify.sh",
    '    *) fail "no API key and HOST=$HOST: anything that can reach this port can use the server. openssl rand -hex 24 > api_key.txt, or unset HOST" ;;',
    '''    *) if [ "${RHOAI_DEPLOYMENT:-0}" = 1 ] && [ "$HOST" = 0.0.0.0 ]; then
         warn "no vLLM API key: RHOAI owns the configured authentication and routing boundary"
       else
         fail "no API key and HOST=$HOST: anything that can reach this port can use the server. openssl rand -hex 24 > api_key.txt, or unset HOST"
       fi ;;''',
)

replace_once(
    root / "verify.sh",
    '''echo "== single-user DFlash2 drafter (optional, SPEC=dflash2)"
if [ -f "$HERE/models/Qwen3.8-27B-DFlash2-W4A16/config.json" ]; then
  $PY -c "import json,sys; c=json.load(open('$HERE/models/Qwen3.8-27B-DFlash2-W4A16/config.json')); assert c['architectures']==['DFlash2DraftModel'] and c['quantization_config']['quant_method']=='compressed-tensors'" 2>/dev/null && ok "DFlash2 drafter present, W4A16 (models/Qwen3.8-27B-DFlash2-W4A16)" || fail "models/Qwen3.8-27B-DFlash2-W4A16 is not a quantized DFlash2DraftModel checkpoint"
  [ -f "$SP/model_executor/models/qwen3_dflash2.py" ] || fail "DFlash2 drafter present but vLLM 0.28.0 native DFlash2 support is missing"
elif [ -f "$HERE/models/Qwen3.8-27B-DFlash2/config.json" ]; then warn "only the bf16 DFlash2 drafter is present (3.85 GB; venv/bin/python prepare/fetch_dflash2.py for the 1 GB W4A16 one)"
else warn "no DFlash2 drafter (venv/bin/python prepare/fetch_dflash2.py; SPEC=dflash2 single-user mode needs it)"; fi''',
    '''echo "== single-user DFlash2 drafter (SPEC=dflash2 requires it)"
DRAFT=${DRAFT:-$HERE/models/Qwen3.8-27B-DFlash2-W4A16}
if [ -f "$DRAFT/config.json" ] && [ -f "$DRAFT/model.safetensors" ]; then
  $PY - "$DRAFT/config.json" <<'DRAFT_CHECK' && ok "quantized DFlash2 drafter at $DRAFT" || fail "malformed or unquantized DFlash2 drafter at $DRAFT"
import json, sys
c = json.load(open(sys.argv[1]))
q = c.get("quantization_config") or {}
assert c.get("architectures") == ["DFlash2DraftModel"]
assert q.get("quant_method") == "compressed-tensors"
assert q.get("quantization_status") == "compressed"
assert any((g.get("weights") or {}).get("num_bits") == 4 for g in (q.get("config_groups") or {}).values())
DRAFT_CHECK
  [ -f "$SP/model_executor/models/qwen3_dflash2.py" ] || fail "DFlash2 native support is missing"
elif [ "${SPEC:-}" = dflash2 ]; then fail "required DFlash2 drafter is missing at $DRAFT"
else warn "DFlash2 drafter not present at $DRAFT (not selected)"; fi''',
)

replace_once(
    root / "docker/prepare.sh",
    '  hf download "$HF_REPO" --local-dir "$BASE"',
    '  hf download "$HF_REPO" --revision "${HF_REVISION:?pin HF_REVISION}" --local-dir "$BASE"',
)
replace_once(
    root / "docker/prepare.sh",
    '''    dflash2) echo "== fetch_dflash2.py (W4A16 DFlash2 drafter for SPEC=dflash2, ~1 GB; optional)"
             python prepare/fetch_dflash2.py "$(dirname "$BASE")/Qwen3.8-27B-DFlash2-W4A16" \\
               || echo "prepare: DFlash2 drafter not fetched (optional: SPEC=dflash2 unavailable; DFLASH2=0 silences this)" ;;''',
    '''    dflash2) echo "== fetch_dflash2.py (required W4A16 DFlash2 drafter)"
             python prepare/fetch_dflash2.py "$(dirname "$BASE")/Qwen3.8-27B-DFlash2-W4A16" ;;''',
)
replace_once(
    root / "docker/prepare.sh",
    "LEFT=$(state | sed 's/\\bdflash2\\b//')",
    "LEFT=$(state)",
)
replace_once(
    root / "docker/prepare.sh",
    '  python prepare/harden_chat_template.py\n',
    '  TEMPLATES=("$BASE/chat_template.jinja")\n'
    '  [ -f "$BASE-fast/chat_template.jinja" ] && TEMPLATES+=("$BASE-fast/chat_template.jinja")\n'
    '  python prepare/harden_chat_template.py "${TEMPLATES[@]}"\n',
)
replace_once(
    root / "prepare/fetch_fast_variant.py",
    'hub = snapshot_download("syvai/qwen3.8-27b-3090-fast-variant",\n',
    'hub = snapshot_download("syvai/qwen3.8-27b-3090-fast-variant",\n'
    '                        revision=os.environ["FAST_OVERLAY_REVISION"],\n',
)
replace_once(
    root / "prepare/fetch_dflash2.py",
    'snapshot_download(REPO, local_dir=D, allow_patterns=["*.json", "*.safetensors", "README.md"])',
    'snapshot_download(REPO, revision=os.environ["DFLASH2_DRAFTER_REVISION"], '
    'local_dir=D, allow_patterns=["*.json", "*.safetensors", "README.md"])',
)

print("RHOAI patches applied to pinned upstream entrypoint, launcher, and verifier")
