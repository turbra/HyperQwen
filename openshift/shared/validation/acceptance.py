#!/usr/bin/env python3
"""Run functional and access checks against the RHOAI endpoint."""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


URL = os.environ["RHOAI_ENDPOINT"].rstrip("/")
TOKEN = os.environ.get("RHOAI_BEARER_TOKEN")
MODEL = os.environ.get("MODEL_NAME", "hyperqwen-27b")


def request(path, payload=None, token=TOKEN):
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(URL + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def expect_json(path, payload=None):
    status, body = request(path, payload)
    if status != 200:
        raise AssertionError(f"{path} returned HTTP {status}: {body[:250]!r}")
    return json.loads(body)


def main(near_limit=False, access="protected", context_length=32768):
    if access == "protected":
        assert TOKEN, "RHOAI_BEARER_TOKEN is required for protected access"
        for path, payload in (("/v1/models", None),
                              ("/v1/chat/completions", {"model": MODEL,
                               "messages": [{"role": "user", "content": "Hello"}],
                               "max_tokens": 8})):
            for credential in (None, "invalid-token"):
                status, _ = request(path, payload, credential)
                assert status == 401, (path, credential is None, status)
        print("authentication: missing and invalid credentials rejected")
    else:
        assert TOKEN is None, "unset RHOAI_BEARER_TOKEN for cluster-local access"
        status, _ = request("/v1/models", token=None)
        assert status == 200, ("cluster-local anonymous access", status)
        print("cluster-local access without a bearer token: PASS")

    models = expect_json("/v1/models")
    assert [entry["id"] for entry in models["data"]] == [MODEL]
    print("model identity: PASS")

    chat = expect_json("/v1/chat/completions", {
        "model": MODEL, "messages": [{"role": "user", "content":
        "Reply with one short sentence confirming you are ready."}],
        "max_tokens": 128, "temperature": 0})
    choice = chat["choices"][0]
    assert choice["finish_reason"] == "stop" and choice["message"]["content"].strip()
    print("ordinary chat: PASS")

    reasoning = expect_json("/v1/chat/completions", {
        "model": MODEL, "messages": [{"role": "user", "content":
        "Think briefly through 7 + 8, then give the answer."}],
        "max_tokens": 256, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": True}})
    choice = reasoning["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"].get("reasoning") and "15" in choice["message"]["content"]
    print("reasoning response: PASS")

    tool = {"type": "function", "function": {"name": "get_weather",
            "description": "Return current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]}}}
    user = {"role": "user", "content": "What is the weather in Toronto? Use the weather tool before answering."}
    called = expect_json("/v1/chat/completions", {
        "model": MODEL, "messages": [user], "tools": [tool], "tool_choice": "required",
        "max_tokens": 256, "temperature": 0})["choices"][0]
    calls = called["message"].get("tool_calls") or []
    assert called["finish_reason"] == "tool_calls" and len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"])["city"] == "Toronto"
    continued = expect_json("/v1/chat/completions", {
        "model": MODEL,
        "messages": [user, {"role": "assistant", "content": None, "tool_calls": calls},
                     {"role": "tool", "tool_call_id": calls[0]["id"],
                      "content": "Toronto: 21 C and sunny."}],
        "max_tokens": 256, "temperature": 0})["choices"][0]
    content = continued["message"]["content"].lower()
    assert continued["finish_reason"] == "stop" and "21" in content and "sunny" in content
    print("tool call and result continuation: PASS")

    status, body = request("/v1/chat/completions", {
        "model": MODEL, "messages": [{"role": "user", "content":
        "Say one short sentence about clear skies."}],
        "stream": True, "max_tokens": 96, "temperature": 0})
    assert status == 200
    events = [line[6:] for line in body.decode().splitlines() if line.startswith("data: ")]
    assert events and events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert chunks and chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert any((chunk["choices"][0]["delta"].get("content") or "").strip()
               for chunk in chunks if chunk.get("choices"))
    print("streaming completion: PASS")

    status, body = request("/v1/chat/completions", {
        "model": MODEL, "messages": [{"role": "user", "content": "word " * (context_length + 1024)}],
        "max_tokens": 16, "temperature": 0})
    assert status == 400
    message = json.loads(body)["error"]["message"]
    assert f"maximum context length is {context_length}" in message
    print("oversized context rejection: PASS")

    if near_limit:
        prompt_words = context_length * 92 // 100
        status, body = request("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "word " * prompt_words + "\nReply with DONE."}],
            "max_tokens": 64, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}})
        assert status == 200, status
        result = json.loads(body)
        assert prompt_words <= result["usage"]["prompt_tokens"] < context_length
        choice = result["choices"][0]
        assert choice["finish_reason"] == "stop" and "DONE" in choice["message"]["content"]
        print(f"valid context ({result['usage']['prompt_tokens']} prompt tokens): PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--near-limit", action="store_true",
                        help="also exercise a valid prompt near the configured context limit")
    parser.add_argument("--context-length", type=int, default=32768,
                        help="expected maximum model length in tokens (default: 32768)")
    parser.add_argument("--access", choices=("protected", "cluster-local"),
                        default="protected", help="expected RHOAI endpoint access mode")
    args = parser.parse_args()
    try:
        main(args.near_limit, args.access, args.context_length)
    except (AssertionError, KeyError, ValueError, urllib.error.URLError) as exc:
        print(f"acceptance failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
