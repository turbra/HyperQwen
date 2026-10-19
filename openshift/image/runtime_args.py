#!/usr/bin/env python3
"""Bridge RHOAI model.args to HyperQwen without shell-string expansion.

The pinned vLLM parser owns flag names, aliases, arity, and type validation.
Deployment options override launcher defaults; JSON subkeys retain vLLM's
native merge behavior. Only serving/artifact invariants are protected here.
"""

import argparse
from dataclasses import dataclass
import json
import os
import sys


class ArgumentError(ValueError):
    pass


@dataclass
class Option:
    dest: str
    suffix: str
    tokens: list[str]
    values: list[str]
    repeatable: bool = False

    @property
    def key(self):
        return self.dest, self.suffix


def serve_parser():
    # This is the same parser factory used by `vllm serve` at the pinned image.
    from vllm.entrypoints.launchers.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    return make_arg_parser(FlexibleArgumentParser())


def normalize(tokens):
    result = []
    for token in tokens:
        if token.startswith("--"):
            name, sep, value = token.partition("=")
            root, dot, suffix = name.partition(".")
            token = root.replace("_", "-") + dot + suffix + sep + value
        elif token.startswith("-O") and len(token) > 2:
            result.extend(["--optimization-level", token[2:].removeprefix("=")])
            continue
        result.append(token)
    return result


def options(tokens, parser):
    words = normalize(tokens)
    result = []
    i = 0
    while i < len(words):
        token = words[i]
        name, equal, value = token.partition("=")
        root, dot, suffix = name.partition(".")
        action = parser._option_string_actions.get(root)
        if action is None:
            # Honor the pinned parser's own unambiguous abbreviations too.
            # HyperQwen itself emits --kv-cache-memory for the native
            # --kv-cache-memory-bytes option.
            parsed = parser._parse_optional(root)
            # Python 3.13 returns a list of option tuples; 3.12 returns one
            # tuple. The pinned image and developer host use these versions.
            match = parsed[0] if isinstance(parsed, list) and parsed else parsed
            action = match[0] if match else None
        if action is None or token == "--":
            label = name if name.startswith("-") else "positional argument"
            raise ArgumentError(f"unknown option or unexpected {label} (use individual vLLM argument tokens)")
        if dot:
            # FlexibleArgumentParser folds dotted JSON arguments into the root.
            arity = 0 if equal else 1
        elif equal:
            if action.nargs == 0:
                raise ArgumentError(f"{name} does not accept an inline value")
            arity = 0
        else:
            pattern = "".join("O" if parser._parse_optional(w) is not None else "A"
                              for w in words[i + 1:])
            try:
                arity = parser._match_argument(action, pattern)
            except argparse.ArgumentError as exc:
                raise ArgumentError(f"missing or invalid value count for {name}") from exc
        values = [value] if equal else words[i + 1:i + 1 + arity]
        if dot and not equal and (not values or values[0].startswith("--")):
            raise ArgumentError(f"missing value for {name}")
        result.append(Option(action.dest, suffix if dot else "",
                             words[i:i + 1 + arity], values,
                             isinstance(action, (argparse._AppendAction, argparse._ExtendAction))))
        i += 1 + arity
    return result


def last_options(groups):
    # Scalar duplicates, including --foo / --no-foo aliases, have last-wins
    # semantics. Keep repeated append/extend actions in their supplied order.
    last = {g.key: i for i, g in enumerate(groups)}
    return [g for i, g in enumerate(groups) if g.repeatable or last[g.key] == i]


def json_object(group):
    try:
        value = json.loads(group.values[0])
    except (IndexError, ValueError) as exc:
        raise ArgumentError(f"{group.tokens[0].split('=')[0]} requires a JSON object") from exc
    if not isinstance(value, dict):
        raise ArgumentError("speculative-config must be a JSON object")
    return value


def check_contract(groups, env):
    fixed = {"host": [env["HOST"]], "port": [env["PORT"]],
             "model": [env["MODEL"]], "tokenizer": [env["MODEL"]],
             "served_model_name": [env["SERVED_MODEL_NAME"]],
             "tensor_parallel_size": ["1"], "pipeline_parallel_size": ["1"],
             "data_parallel_size": ["1"]}
    for g in groups:
        if g.dest in {"api_key", "hf_token", "config", "help", "version"}:
            raise ArgumentError(f"{g.dest}: use the managed authentication/artifact configuration, not an inline credential or alternate command/config file")
        if g.dest in fixed and (g.suffix or g.values != fixed[g.dest]):
            raise ArgumentError(f"{g.dest} conflicts with the RHOAI listener, identity, artifact, or single-GPU contract")
        if g.dest in {"headless", "grpc"} and (not g.tokens[0].startswith("--no-") and g.values != ["false"]):
            raise ArgumentError(f"{g.dest} conflicts with the RHOAI HTTP listener")
        if g.dest == "speculative_config":
            cfg = {g.suffix: json.loads(g.values[0]) if g.values[0].isdigit() else g.values[0]} if g.suffix else json_object(g)
            if cfg.get("model", env["DRAFT"]) != env["DRAFT"] or cfg.get("method", "dflash") != "dflash":
                raise ArgumentError("speculative-config must retain the verified DFlash2 artifact and dflash method")


def launcher_environment(groups, env):
    result = dict(env)
    check_contract(groups, env)
    destinations = {g.dest for g in groups}
    names = {"max_model_len": "MAX_LEN", "max_num_seqs": "MAX_SEQS",
             "gpu_memory_utilization": "GPU_UTIL", "api_server_count": "API_SERVERS",
             "kv_offloading_size": "KV_OFFLOAD_GB"}
    for g in groups:
        if g.dest in names and not g.suffix:
            if len(g.values) != 1:
                raise ArgumentError(f"{g.dest} requires one value")
            if g.dest in {"max_model_len", "max_num_seqs", "api_server_count"}:
                try:
                    valid = int(g.values[0]) > 0
                except ValueError:
                    valid = False
                if not valid:
                    raise ArgumentError(f"{g.dest} must be a positive integer for HyperQwen's derived cache configuration")
            result[names[g.dest]] = g.values[0]
        elif g.dest == "enable_prefix_caching":
            result["PREFIX_CACHE"] = "0" if g.tokens[0].startswith("--no-") else "1"
        elif g.dest == "speculative_config":
            cfg = {g.suffix: g.values[0]} if g.suffix else json_object(g)
            if "num_speculative_tokens" in cfg:
                try:
                    count = int(cfg["num_speculative_tokens"])
                    if count <= 0:
                        raise ValueError
                except (TypeError, ValueError) as exc:
                    raise ArgumentError("num_speculative_tokens must be positive") from exc
                result["DFLASH_TOKENS"] = str(count)
            if "draft_sample_method" in cfg:
                result["DRAFT_SAMPLE"] = str(cfg["draft_sample_method"])
    if result.get("PTH_FA") == "1" and any(g.dest in {
            "attention_backend", "kv_cache_dtype", "speculative_config",
            "kv_transfer_config", "kv_offloading_size"} for g in groups):
        raise ArgumentError("PTH_FA=1 owns the attention/speculation configuration and is incompatible with these overrides; select a compatible HyperQwen profile")
    # Upstream detects these flags by searching its EXTRA_ARGS string. Keep
    # the same conditional defaults when flags arrive through model.args,
    # without flattening structured values into that shell-string interface.
    if destinations & {"attention_backend", "kv_cache_dtype", "speculative_config",
                       "kv_transfer_config", "kv_offloading_size"}:
        if not result.get("PTH_FA"):
            result["PTH_FA"] = "0"
    if destinations & {"kv_transfer_config", "kv_offloading_size"}:
        if result.get("FA2_FP8KV") == "1":
            raise ArgumentError("FA2_FP8KV=1 is incompatible with a KV connector")
        if not result.get("FA2_FP8KV"):
            result["FA2_FP8KV"] = "0"
        if not result.get("PYTORCH_CUDA_ALLOC_CONF"):
            result["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    return result


def merge(defaults, supplied, parser, env):
    base = last_options(options(defaults, parser))
    custom = last_options(options(supplied, parser))
    check_contract(custom, env)
    keys = {g.key for g in custom}
    roots = {g.dest for g in custom if not g.suffix}
    retained = [g for g in base if g.key not in keys and g.dest not in roots]
    # The verified drafter and launcher-derived speculation defaults remain
    # present when a deployment overrides only selected speculative fields.
    for g in custom:
        if g.dest == "speculative_config" and not g.suffix:
            original = next((b for b in base if b.dest == g.dest and not b.suffix), None)
            cfg = (json_object(original) if original else {}) | json_object(g)
            g = Option(g.dest, "", ["--speculative-config", json.dumps(cfg)], [json.dumps(cfg)])
        retained.append(g)
    return [token for g in retained for token in g.tokens]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mode, args = argv[0], argv[1:]
    env = dict(os.environ)
    parser = serve_parser()
    if mode == "launch":
        groups = last_options(options(args, parser))
        env = launcher_environment(groups, env)
        env["RHOAI_RUNTIME_ARGS_JSON"] = json.dumps(args)
        os.execvpe("bash", ["bash", "single-user/start_qwen.sh"], env)
    elif mode == "exec":
        if len(args) < 3 or args[1:3] != ["serve", env["MODEL"]]:
            raise ArgumentError("unexpected launcher executable/model shape")
        try:
            supplied = json.loads(env.get("RHOAI_RUNTIME_ARGS_JSON", "[]"))
        except ValueError as exc:
            raise ArgumentError("invalid deployment argument transport") from exc
        if not isinstance(supplied, list) or not all(isinstance(s, str) for s in supplied):
            raise ArgumentError("invalid deployment argument transport")
        merged = merge(args[3:], supplied, parser, env)
        # Real vLLM validation, without initializing an engine or fetching weights.
        parser.parse_args([env["MODEL"], *merged])
        command = args[:3] + merged
        if env.get("PRINT_ARGV") == "1":
            print(json.dumps(command))
            return
        os.execvpe(command[0], command, env)
    else:
        raise ArgumentError("expected launch or exec")


if __name__ == "__main__":
    try:
        main()
    except (ArgumentError, KeyError, IndexError) as exc:
        print(f"RHOAI arguments: {exc}", file=sys.stderr)
        raise SystemExit(2)
