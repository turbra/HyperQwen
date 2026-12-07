"""Exercise the integrated upstream MTP recipe using vLLM's actual parser."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

here = Path("/app/rhoai")
sys.path.insert(0, str(here))
import entrypoint
from vllm.platforms import current_platform

env = os.environ | {"MODE": "mtp", "MODEL": "/mnt/models/target", "PORT": "8080",
                    "HOST": "127.0.0.1", "SERVED_MODEL_NAME": "test-deployment", "WARMUP": "0",
                    "QWEN4_MODEL_ARGS": json.dumps(["--max-model-len=32768", "--max-num-seqs=4"])}
# Capture bash's real argv at the exec boundary without starting an engine.
source = Path("/app/qwen4/serve.sh").read_text()
exec_cmd = "exec /app/venv/bin/python /app/rhoai/entrypoint.py --launch-engine"
assert source.count(exec_cmd) == 2
source = source.replace('HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)', "HERE=/app/qwen4")
source = source.replace(exec_cmd, """exec python -c 'import sys,json;print(json.dumps(sys.argv[1:]))'""")
with tempfile.NamedTemporaryFile("w", suffix=".sh") as recipe:
    recipe.write(source)
    recipe.flush()
    defaults = json.loads(subprocess.check_output(["bash", recipe.name], env=env, text=True).strip().splitlines()[-1])
with patch.object(current_platform, "device_type", "cuda"):
    argv = entrypoint.command(defaults, env)
    assert argv.count("--max-model-len=32768") == 1 and "--max-model-len" not in argv
    assert argv.count("--max-num-seqs=4") == 1 and "--max-num-seqs" not in argv
    assert argv[argv.index("--served-model-name") + 1] == "test-deployment"
    for unsafe in ("--host=0.0.0.0", "--speculative-config.method=dflash", "--mamba-ssm-cache-dtype=float16"):
        try:
            entrypoint.command(defaults, env | {"QWEN4_MODEL_ARGS": json.dumps([unsafe])})
        except ValueError:
            continue
        raise AssertionError("incompatible setting accepted")
print("Qwen4 native parser and launcher checks passed")
