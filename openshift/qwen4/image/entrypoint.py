"""Integrate the native Qwen4 launcher with KServe model.args."""
import json
import os
from pathlib import Path
import sys

from release import verify
from runtime_args import ArgumentError, check_contract, check_listener, merge, options


def serve_parser():
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    return make_arg_parser(FlexibleArgumentParser())


def contract(groups, env):
    # The common listener, single-GPU and identity checks also apply to Qwen4.
    check_contract([g for g in groups if g.dest != "speculative_config"], env)
    for g in groups:
        if g.dest == "speculative_config":
            config = {g.suffix: g.values[0]} if g.suffix else json.loads(g.values[0])
            if set(config) - {"method", "num_speculative_tokens"} or config.get("method", "mtp") != "mtp":
                raise ArgumentError("Qwen4 requires the verified native MTP head")
            if int(config.get("num_speculative_tokens", 2)) != 2:
                raise ArgumentError("the Qwen4 MTP profile requires two draft tokens")
        if g.dest == "mamba_ssm_cache_dtype" and g.values != ["bfloat16"]:
            raise ArgumentError("Qwen4 native MTP requires BF16 recurrent state")


def start(argv):
    env = dict(os.environ)
    root = Path("/mnt/models")
    check_listener({"host": env.get("HOST"), "port": env.get("PORT")})
    if env.get("MODEL") != str(root / "target") or env.get("MODE") != "mtp" or not env.get("SERVED_MODEL_NAME"):
        raise ArgumentError("Qwen4 requires the mounted MTP target and deployment model name")
    parser = serve_parser()
    supplied = options(argv, parser)
    contract(supplied, env)
    for group in supplied:
        if group.dest in {"max_model_len", "max_num_seqs"}:
            value = int(group.values[0])
            if value < 1:
                raise ArgumentError("context and sequence limits must be positive")
            env["MML" if group.dest == "max_model_len" else "SEQS"] = str(value)
    verify(root, env["EXPECTED_MANIFEST_SHA256"])
    env.update(HF_HUB_OFFLINE="1", QWEN4_MODEL_ARGS=json.dumps(argv))
    os.execve("/bin/bash", ["bash", "/app/qwen4/serve.sh"], env)


def command(defaults, env):
    parser = serve_parser()
    merged = merge(defaults, json.loads(env["QWEN4_MODEL_ARGS"]), parser, env, contract=contract)
    parsed = parser.parse_args([env["MODEL"], *merged])
    check_listener(vars(parsed))
    return ["vllm", "serve", env["MODEL"], *merged]


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["--launch-engine"] and "QWEN4_MODEL_ARGS" in os.environ:
            os.execvp("vllm", command(sys.argv[2:], os.environ))
        else:
            start(sys.argv[1:])
    except (ValueError, KeyError, IndexError) as exc:
        sys.exit(f"Qwen4 startup: {exc}")
