#!/usr/bin/env python3
"""Demonstrate the prefix-cache benefit for prefill on llama-server.

Sends a ~2.9k-token document four times:
  1. cold, prompt caching enabled
  2. identical prompt again (full prefix hit)
  3. same prefix, different tail (partial hit)
  4. prompt caching disabled

Usage: python3 prefill_cache.py [port]
"""
import json
import sys
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18080
BASE = f"http://127.0.0.1:{PORT}"

PREFIX = "This is a long document used to test prefix caching. " * 520
TAIL1 = "\n\nSummarize the document above in one sentence."
TAIL2 = "\n\nWhat sentence repeats throughout the document?"


def ask(text, cache=True):
    body = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 24,
        "temperature": 0.2,
        "stream": True,
        "cache_prompt": cache,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    first = None
    usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            p = line[6:].strip()
            if p == b"[DONE]":
                break
            d = json.loads(p)
            if d.get("usage"):
                usage = d["usage"]
            ch = d.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if first is None:
                        first = time.time()
    ttft = (first - t0) if first else None
    pt = (usage or {}).get("prompt_tokens")
    return round(ttft, 3) if ttft else None, pt


print("req1 same prompt, cache=true :", ask(PREFIX + TAIL1, True))
print("req2 same prompt again       :", ask(PREFIX + TAIL1, True))
print("req3 same prefix new tail    :", ask(PREFIX + TAIL2, True))
print("req4 same prompt, cache=false:", ask(PREFIX + TAIL1, False))
