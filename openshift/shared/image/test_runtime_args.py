import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import runtime_args as adapter


ENV = {"HOST": "127.0.0.1", "PORT": "8080", "MODEL": "/mnt/models/target",
       "DRAFT": "/mnt/models/drafter", "SERVED_MODEL_NAME": "hyperqwen-27b"}
DEFAULTS = ["--host", "127.0.0.1", "--port", "8080", "--served-model-name", "hyperqwen-27b",
            "--max-model-len", "32768", "--max-num-seqs", "4",
            "--gpu-memory-utilization", "0.93", "--enable-prefix-caching",
            "--speculative-config", json.dumps({"method": "dflash", "model": ENV["DRAFT"],
                                               "num_speculative_tokens": 7})]


def fake_parser():
    """CPU-only argv transport fixture, not a substitute for vLLM validation."""
    p = argparse.ArgumentParser()
    p.add_argument("model_tag", nargs="?")
    for name in ("host", "model", "tokenizer", "api-key", "hf-token", "config", "chat-template",
                 "attention-backend", "kv-cache-dtype", "mamba-ssm-cache-dtype", "reasoning-parser",
                 "tool-call-parser", "tool-strict-level", "speculative-config", "compilation-config",
                 "kv-transfer-config", "mamba-cache-mode", "prefix-cache-retention-interval",
                 "uds", "ssl-keyfile", "ssl-certfile"):
        p.add_argument("--" + name)
    for name in ("port", "max-model-len", "max-num-seqs", "api-server-count", "seed",
                 "max-num-batched-tokens", "sse-keep-alive-interval", "block-size",
                 "prefix-match-unit", "optimization-level"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--gpu-memory-utilization", type=float)
    p.add_argument("--kv-offloading-size", type=float)
    p.add_argument("--kv-cache-memory-bytes", type=int)
    p.add_argument("--tensor-parallel-size", "-tp", type=int)
    p.add_argument("--pipeline-parallel-size", type=int)
    p.add_argument("--data-parallel-size", type=int)
    p.add_argument("--served-model-name", nargs="+")
    p.add_argument("--middleware", action="append")
    p.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction)
    for name in ("enforce-eager", "enable-auto-tool-choice", "enable-prompt-tokens-details",
                 "disable-log-requests", "language-model-only", "headless", "grpc"):
        p.add_argument("--" + name, action="store_true")
    p.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction)
    return p


class RuntimeArgumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("RHOAI_TEST_REAL_PARSER") == "1":
            from vllm.platforms import current_platform
            # Parser default factories require a device type even though no
            # engine is created. Build hosts have no GPU; mock only this fact,
            # not vLLM's real option definitions, types, or parser behavior.
            with patch.object(current_platform, "device_type", "cuda"):
                cls.parser = adapter.serve_parser()
        else:
            cls.parser = fake_parser()

    def merged(self, values):
        result = adapter.merge(DEFAULTS, values, self.parser, ENV)
        self.parser.parse_args([ENV["MODEL"], *result])
        return result

    def test_default_unchanged(self):
        self.assertEqual(self.merged([]), DEFAULTS)

    def test_deployment_overrides_equals_and_two_token_and_alias(self):
        args = ["--max_model_len=8192", "--max-num-seqs", "2",
                "--gpu-memory-utilization", "0.9", "-tp=1", "--enforce-eager"]
        out = self.merged(args)
        self.assertNotIn("32768", out)
        self.assertIn("--max-model-len=8192", out)
        env = adapter.launcher_environment(adapter.options(args, self.parser), ENV, self.parser)
        self.assertEqual((env["MAX_LEN"], env["MAX_SEQS"], env["GPU_UTIL"]), ("8192", "2", "0.9"))

    def test_boolean_negative_and_negative_number(self):
        out = self.merged(["--no-enable-prefix-caching", "--seed", "-1"])
        self.assertNotIn("--enable-prefix-caching", out)
        self.assertEqual(out[-2:], ["--seed", "-1"])
        env = adapter.launcher_environment(adapter.options(["--no-enable-prefix-caching"], self.parser), ENV, self.parser)
        self.assertEqual(env["PREFIX_CACHE"], "0")

    def test_scalar_duplicate_last_wins(self):
        out = self.merged(["--max-model-len", "4096", "--max-model-len=8192"])
        self.assertNotIn("4096", out)
        self.assertEqual(sum(s.startswith("--max-model-len") for s in out), 1)

    def test_repeatable_options_keep_each_deployment_value(self):
        supplied = ["--middleware", "example.first", "--middleware", "example.second"]
        out = adapter.merge(["--middleware", "example.default"], supplied, self.parser, ENV)
        self.assertEqual(out, supplied)

    def test_json_and_whitespace_are_one_argument(self):
        value = '{"message": "two words; $(touch /tmp/not-a-command)", "x_y": "*"}'
        out = self.merged(["--chat-template", value])
        self.assertEqual(out[-1], value)
        self.assertEqual(out[-2], "--chat-template")

    def test_dotted_configuration_retains_base(self):
        base = ["--compilation-config", '{"custom_ops":["+rms_norm"]}']
        out = adapter.merge(base, ["--compilation_config.cudagraph_mode=NONE"], self.parser, ENV)
        self.assertEqual(out, base + ["--compilation-config.cudagraph_mode=NONE"])
        if os.environ.get("RHOAI_TEST_REAL_PARSER") == "1":
            self.parser.parse_args([ENV["MODEL"], *out])

    def test_speculation_override_keeps_verified_artifact_and_geometry(self):
        supplied = ["--speculative-config", '{"num_speculative_tokens":3}']
        out = self.merged(supplied)
        cfg = json.loads(out[out.index("--speculative-config") + 1])
        self.assertEqual((cfg["method"], cfg["model"], cfg["num_speculative_tokens"]),
                         ("dflash", ENV["DRAFT"], 3))
        self.assertEqual(adapter.launcher_environment(adapter.options(supplied, self.parser), ENV, self.parser)["DFLASH_TOKENS"], "3")

    def test_partial_compilation_override_preserves_derived_graph_limit(self):
        base = ["--compilation-config", '{"max_cudagraph_capture_size":32,"custom_ops":["+silu_and_mul"]}']
        out = adapter.merge(base, ["--compilation-config", '{"cudagraph_mode":"PIECEWISE"}'], self.parser, ENV)
        self.assertEqual(out.count("--compilation-config"), 1)
        cfg = json.loads(out[1])
        self.assertEqual(cfg, {"max_cudagraph_capture_size": 32, "custom_ops": ["+silu_and_mul"],
                               "cudagraph_mode": "PIECEWISE"})

    def test_cache_bytes_and_scheduler_reach_launcher(self):
        supplied = ["--kv-cache-memory-bytes=3000000000", "--no-async-scheduling"]
        env = adapter.launcher_environment(adapter.options(supplied, self.parser), ENV, self.parser)
        self.assertEqual((env["KV_MEM"], env["ASYNC_SCHED"]), ("3000000000", "0"))

    def test_long_lookup_blocks_reject_async_and_undersized_buffers(self):
        for supplied, extra in [
                (["--speculative-config", '{"num_speculative_tokens":15}', "--async-scheduling"], {}),
                (["--speculative-config", '{"num_speculative_tokens":15}'], {"ASYNC_SCHED": "1"}),
                ([], {"VLLM_SPEC_DECODE_ATTN_QMAX": "7"}),
                ([], {"VLLM_SPEC_DECODE_ATTN_QMAX": "invalid"})]:
            with self.subTest(supplied=supplied, extra=extra), self.assertRaises(adapter.ArgumentError):
                adapter.launcher_environment(adapter.options(supplied, self.parser), ENV | extra, self.parser)
        supplied = ["--speculative-config", '{"num_speculative_tokens":15}', "--no-async-scheduling"]
        env = adapter.launcher_environment(adapter.options(supplied, self.parser), ENV, self.parser)
        self.assertEqual((env["DFLASH_TOKENS"], env["ASYNC_SCHED"]), ("15", "0"))

    def test_recurrent_dtype_override_replaces_default(self):
        out = adapter.merge(DEFAULTS + ["--mamba-ssm-cache-dtype", "float16"],
                            ["--mamba-ssm-cache-dtype=bfloat16"], self.parser, ENV)
        parsed = self.parser.parse_args([ENV["MODEL"], *out])
        self.assertEqual(parsed.mamba_ssm_cache_dtype, "bfloat16")
        self.assertNotIn("float16", out)

    @unittest.skipUnless(os.environ.get("RHOAI_TEST_REAL_PARSER") == "1", "requires pinned vLLM image")
    def test_native_units_and_dotted_speculation_reach_derivation(self):
        supplied = ["--max-model-len=32K", "--speculative-config", '{"num_speculative_tokens":5}',
                    "--speculative-config.num_speculative_tokens=3"]
        env = adapter.launcher_environment(adapter.options(supplied, self.parser), ENV, self.parser)
        self.assertEqual((env["MAX_LEN"], env["DFLASH_TOKENS"]), ("32768", "3"))

    def test_kv_connector_and_attention_defaults_reach_launcher(self):
        groups = adapter.options(["--kv-transfer-config", '{"kv_connector":"OffloadingConnector","kv_role":"kv_both"}'], self.parser)
        for initial in (ENV, ENV | {"PTH_FA": "", "FA2_FP8KV": "", "PYTORCH_CUDA_ALLOC_CONF": ""}):
            env = adapter.launcher_environment(groups, initial, self.parser)
            self.assertEqual((env["PTH_FA"], env["FA2_FP8KV"], env["PYTORCH_CUDA_ALLOC_CONF"]),
                             ("0", "0", "expandable_segments:False"))
        for explicit in ({"PTH_FA": "1"}, {"FA2_FP8KV": "1"}):
            with self.assertRaises(adapter.ArgumentError):
                adapter.launcher_environment(groups, ENV | explicit, self.parser)
        attention = adapter.options(["--attention-backend", "TRITON_ATTN"], self.parser)
        self.assertEqual(adapter.launcher_environment(attention, ENV, self.parser)["PTH_FA"], "0")

    def test_invariant_conflicts_fail_with_no_value_disclosure(self):
        for supplied in (["--port=9000"], ["--host=0.0.0.0"], ["--model=/other"],
                         ["--served-model-name=other"], ["-tp=2"], ["--api-key=secret-value"],
                         ["--speculative-config", '{"model":"/other"}'], ["--headless"],
                         ["--speculative-config.method=mtp"]):
            with self.subTest(option=supplied[0].split("=")[0]):
                with self.assertRaises(adapter.ArgumentError) as caught:
                    self.merged(supplied)
                self.assertNotIn("secret-value", str(caught.exception))

    def test_noncanonical_listener_environment_is_rejected(self):
        for host in ("0.0.0.0", "::", "::1", "localhost", "127.0.0.2", ""):
            with self.subTest(host=host), self.assertRaises(adapter.ArgumentError):
                adapter.launcher_environment([], ENV | {"HOST": host}, self.parser)
        with self.assertRaises(adapter.ArgumentError):
            adapter.launcher_environment([], ENV | {"PORT": "9000"}, self.parser)

    def test_host_encodings_cannot_override_loopback(self):
        for supplied in (["--host", "0.0.0.0"], ["--host=::"],
                         ["--ho=0.0.0.0"], ["--host.value=0.0.0.0"],
                         ["--host=127.0.0.1", "--host=0.0.0.0"]):
            with self.subTest(args=supplied), self.assertRaises(adapter.ArgumentError):
                self.merged(supplied)
        self.merged(["--host=0.0.0.0", "--host=127.0.0.1"])

    def test_exec_checks_unsafe_launcher_defaults_before_running(self):
        unsafe = list(DEFAULTS)
        unsafe[unsafe.index("--host") + 1] = "0.0.0.0"
        with patch.dict(os.environ, ENV, clear=True), patch.object(adapter, "serve_parser", return_value=self.parser), patch.object(os, "execvpe") as execute:
            with self.assertRaises(adapter.ArgumentError):
                adapter.main(["exec", "venv/bin/vllm", "serve", ENV["MODEL"], *unsafe])
            execute.assert_not_called()

    def test_alternate_listener_transports_fail_before_exec(self):
        for supplied in (["--uds=/tmp/not-a-listener.sock"], ["--grpc"],
                         ["--headless"], ["--ssl-keyfile=/tmp/not-a-key"],
                         ["--ssl-certfile=/tmp/not-a-cert"]):
            with self.subTest(option=supplied[0].split("=")[0]):
                env = ENV | {"RHOAI_RUNTIME_ARGS_JSON": json.dumps(supplied)}
                with patch.dict(os.environ, env, clear=True), patch.object(adapter, "serve_parser", return_value=self.parser), patch.object(os, "execvpe") as execute:
                    with self.assertRaises(adapter.ArgumentError):
                        adapter.main(["exec", "venv/bin/vllm", "serve", ENV["MODEL"], *DEFAULTS])
                    execute.assert_not_called()

    def test_bad_options_and_missing_values_fail(self):
        for supplied in (["--not-a-vllm-option"], ["--max-model-len"], ["unexpected"],
                         ["--port", "--enforce-eager"], ["--max-model-len=0"]):
            with self.subTest(supplied=supplied):
                with self.assertRaises(adapter.ArgumentError):
                    adapter.launcher_environment(adapter.options(supplied, self.parser), ENV, self.parser)

    def test_exec_uses_tokenized_final_argv(self):
        supplied = ["--max-model-len=8192", "--chat-template", "two words\n*; no shell"]
        env = ENV | {"RHOAI_RUNTIME_ARGS_JSON": json.dumps(supplied)}
        with patch.dict(os.environ, env, clear=True), patch.object(adapter, "serve_parser", return_value=self.parser), patch.object(os, "execvpe") as execute:
            adapter.main(["exec", "venv/bin/vllm", "serve", ENV["MODEL"], *DEFAULTS])
        command = execute.call_args.args[1]
        self.assertEqual(command[-1], supplied[-1])
        self.assertIn("--max-model-len=8192", command)

    @unittest.skipUnless(os.environ.get("RHOAI_TEST_REAL_PARSER") == "1", "requires pinned vLLM image")
    def test_full_pinned_launcher_argv_with_real_parser(self):
        source = Path(os.environ["RHOAI_SOURCE_ROOT"])
        with tempfile.TemporaryDirectory() as tmp:
            env = {"PATH": os.environ["PATH"], "HOME": tmp, "PRINT_ARGV": "1",
                   "VLLM_OFFLOAD_KEEP_SHM": "1", "SPEC": "dflash2", "CTX": "fast",
                   "MAX_LEN": "32768", "MAX_SEQS": "4", **ENV}
            env["DRAFT"] = tmp
            run = subprocess.run(["bash", "single-user/start_qwen.sh"], cwd=source,
                                 env=env, text=True, capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            command = run.stdout.splitlines()
            self.assertEqual(command[:3], ["venv/bin/vllm", "serve", ENV["MODEL"]])
            merged = adapter.merge(command[3:], ["--max-model-len=8192", "--max-num-batched-tokens=1024"], self.parser, env)
            parsed = self.parser.parse_args([ENV["MODEL"], *merged])
            self.assertEqual(parsed.max_model_len, 8192)
            self.assertEqual(parsed.max_num_batched_tokens, 1024)


class LauncherProcessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        here = Path(__file__).resolve().parent
        source = Path(os.environ["RHOAI_SOURCE_ROOT"]) if "RHOAI_SOURCE_ROOT" in os.environ else here.parents[2]
        files = ("docker/entrypoint.sh", "docker/prepare.sh", "single-user/start_qwen.sh",
                 "verify.sh", "prepare/fetch_fast_variant.py", "prepare/fetch_dflash2.py",
                 "launcher_common.sh", "resolve_config.sh", "resolve_api_key.sh", "single-user/select_model.sh")
        for name in files:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        if "runtime_args.py launch" not in (self.root / "docker/entrypoint.sh").read_text():
            subprocess.run([sys.executable, str(source / "openshift/qwen3.8-27b/image/apply_runtime_patches.py")],
                           env=os.environ | {"RHOAI_PATCH_ROOT": str(self.root)}, check=True, capture_output=True)
        entrypoint = self.root / "docker/entrypoint.sh"
        entrypoint.write_text(entrypoint.read_text().replace("/app", str(self.root)))
        (self.root / "rhoai").mkdir()
        shutil.copyfile(here / "runtime_args.py", self.root / "rhoai/runtime_args.py")
        shutil.copyfile(__file__, self.root / "rhoai/test_runtime_args.py")
        # Verification itself has independent tests. These sentinels prove its
        # happens-before relationship to the final argv adapter, without weights.
        (self.root / "rhoai/artifact_manifest.py").write_text('import sys; print("manifest-checked", file=sys.stderr)\n')
        (self.root / "verify.sh").write_text('echo upstream-checked >&2\n')
        for package in ("vllm", "vllm/entrypoints", "vllm/entrypoints/launchers", "vllm/utils"):
            p = self.root / "stub" / package
            p.mkdir(parents=True, exist_ok=True)
            (p / "__init__.py").touch()
        (self.root / "stub/vllm/entrypoints/launchers/cli_args.py").write_text('from test_runtime_args import fake_parser\ndef make_arg_parser(p): return fake_parser()\n')
        (self.root / "stub/vllm/utils/argparse_utils.py").write_text('from argparse import ArgumentParser as FlexibleArgumentParser\n')
        (self.root / "venv/bin").mkdir(parents=True)
        (self.root / "venv/bin/python").symlink_to(sys.executable)
        (self.root / "target").mkdir()
        (self.root / "drafter").mkdir()
        binary = self.root / "venv/bin/vllm"
        binary.write_text('#!' + sys.executable + '\nimport json,os,signal,sys,time\n'
                          'if os.environ.get("WAIT_FOR_SIGNAL"): signal.signal(signal.SIGTERM,lambda *a:sys.exit(0))\n'
                          'print(json.dumps({"argv":sys.argv,"MAX_LEN":os.environ.get("MAX_LEN"),"PREFIX_CACHE":os.environ.get("PREFIX_CACHE"),"QMAX":os.environ.get("VLLM_SPEC_DECODE_ATTN_QMAX")}),flush=True)\n'
                          'if os.environ.get("WAIT_FOR_SIGNAL"):\n'
                          ' open(os.environ["READY_FILE"],"w").close()\n'
                          ' time.sleep(30)\n')
        binary.chmod(0o755)
        self.env = {"PATH": os.environ["PATH"], "HOME": str(self.root),
                    "PYTHONPATH": str(self.root / "stub") + ":" + str(self.root / "rhoai"),
                    "RHOAI_DEPLOYMENT": "1", "PREPARE": "0", "VERIFY": "1", "SPEC": "dflash2",
                    "CTX": "fast", "HOST": "127.0.0.1", "PORT": "8080", "SERVED_MODEL_NAME": "hyperqwen-27b",
                    "MODEL": str(self.root / "target"), "DRAFT": str(self.root / "drafter"),
                    "MAX_LEN": "32768", "MAX_SEQS": "4", "VLLM_OFFLOAD_KEEP_SHM": "1"}

    def test_entrypoint_to_launcher_to_final_process(self):
        literal = 'two words\n*; $(touch SHOULD_NOT_EXIST)'
        run = subprocess.run(["bash", "docker/entrypoint.sh", "single", "--max-model-len=8192",
                              "--no-enable-prefix-caching", "--chat-template", literal],
                             cwd=self.root, env=self.env, text=True, capture_output=True, timeout=20)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout.splitlines()[-1])
        self.assertIn("--max-model-len=8192", result["argv"])
        self.assertEqual(result["MAX_LEN"], "8192")
        self.assertEqual(result["PREFIX_CACHE"], "0")
        self.assertEqual(result["argv"][-1], literal)
        self.assertFalse((self.root / "SHOULD_NOT_EXIST").exists())
        self.assertIn("manifest-checked", run.stderr)
        self.assertIn("upstream-checked", run.stderr)

    def test_no_arguments_preserve_full_upstream_command(self):
        baseline = subprocess.run(["bash", "single-user/start_qwen.sh"], cwd=self.root,
                                  env=self.env | {"RHOAI_DEPLOYMENT": "0", "PRINT_ARGV": "1"},
                                  text=True, capture_output=True, timeout=20)
        run = subprocess.run(["bash", "docker/entrypoint.sh", "single"], cwd=self.root,
                             env=self.env, text=True, capture_output=True, timeout=20)
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout.splitlines()[-1])["argv"], baseline.stdout.splitlines())

    def test_dependent_geometry_and_pin_follow_deployment_arguments(self):
        run = subprocess.run(["bash", "docker/entrypoint.sh", "single", "--max-num-seqs=2",
                              "--speculative-config", '{"num_speculative_tokens":3}',
                              "--kv-cache-memory-bytes=3000000000"], cwd=self.root,
                             env=self.env, text=True, capture_output=True, timeout=20)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout.splitlines()[-1])
        command = result["argv"]
        self.assertEqual(json.loads(command[command.index("--compilation-config") + 1])["max_cudagraph_capture_size"], 8)
        cfg = json.loads(command[command.index("--speculative-config") + 1])
        self.assertEqual((cfg["model"], cfg["num_speculative_tokens"], result["QMAX"]),
                         (self.env["DRAFT"], 3, "4"))
        self.assertIn("--kv-cache-memory-bytes=3000000000", command)
        self.assertFalse(any(s.startswith("--kv-cache-memory=") for s in command))

    def test_unsafe_environment_and_conflicting_args_fail_before_exec(self):
        for args, extra_env in [([], {"EXTRA_ARGS": "--enforce-eager"}),
                                ([], {"HOST": "0.0.0.0"}),
                                ([], {"HOST": "::"}),
                                ([], {"HOST": "localhost"}),
                                (["--host=0.0.0.0"], {}),
                                (["--port=9000"], {}),
                                (["--api-key=not-a-real-token"], {})]:
            with self.subTest(args=[s.split("=")[0] for s in args], extra_env=bool(extra_env)):
                run = subprocess.run(["bash", "docker/entrypoint.sh", "single", *args],
                                     cwd=self.root, env=self.env | extra_env,
                                     text=True, capture_output=True, timeout=20)
                self.assertNotEqual(run.returncode, 0)
                self.assertNotIn('"argv":', run.stdout)
                self.assertNotIn("not-a-real-token", run.stderr)

    def test_foreground_exec_propagates_sigterm(self):
        ready = self.root / "server-ready"
        run = subprocess.Popen(["bash", "docker/entrypoint.sh", "single"], cwd=self.root,
                               env=self.env | {"WAIT_FOR_SIGNAL": "1", "READY_FILE": str(ready)}, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: run.kill() if run.poll() is None else None)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if ready.exists():
                break
            if run.poll() is not None:
                self.fail(run.stderr.read())
            time.sleep(0.02)
        else:
            self.fail("launcher did not reach foreground process")
        run.send_signal(signal.SIGTERM)
        stdout, stderr = run.communicate(timeout=3)
        self.assertEqual(run.returncode, 0, stderr)
        self.assertIn('"argv":', stdout)


if __name__ == "__main__":
    unittest.main()
