"""Tie the pinned launcher's API model name to the RHOAI deployment."""
from pathlib import Path

launcher = Path("/app/qwen4/serve.sh")
text = launcher.read_text()
needle = "common=(--served-model-name qwen4 "
if text.count(needle) != 1:
    raise ValueError("unexpected Qwen4 launcher")
launcher.write_text(text.replace(needle, 'common=(--served-model-name "${SERVED_MODEL_NAME:?}" '))
text = launcher.read_text()
needle = 'exec vllm serve "$MODEL"'
if text.count(needle) != 2:
    raise ValueError("unexpected Qwen4 engine invocation")
launcher.write_text(text.replace(needle, 'exec /app/venv/bin/python /app/rhoai/entrypoint.py --launch-engine'))
