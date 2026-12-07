#!/usr/bin/env python3
"""Single-request latency benchmark for Qwen4-35B-A3B served by llama-server in Docker.

Measures time-to-first-token (TTFT), prompt-processing rate and decode rate for a
short prompt and a ~1.5k-token prompt. Prompt caching is disabled per request so
that the numbers reflect cold prefill.

Environment:
  HOST_MODELS       host directory mounted into the container (default /root/models)
  MODEL_DIR         model directory, visible at the same path inside the container
  HOST_LLAMA_BUILD  host build directory of llama.cpp (default /root/llama.cpp-qwen4/build)
  BENCH_CONTAINER   docker container name (default qwen4-bench)
  BENCH_PORT        host/container port (default 18080)
  CUDA_IMAGE        container image (default nvidia/cuda:13.2.0-devel-ubuntu24.04)
  WITH_MMPROJ=1     also load the vision projector
"""
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

HOST_MODELS = os.environ.get("HOST_MODELS", "/root/models")
MODEL_DIR = os.environ.get("MODEL_DIR", f"{HOST_MODELS}/Qwen4-35B-A3B-GGUF")
HOST_BUILD = os.environ.get("HOST_LLAMA_BUILD", "/root/llama.cpp-qwen4/build")
MODEL = f"{MODEL_DIR}/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
MMPROJ = f"{MODEL_DIR}/mmproj-Qwen4-35B-A3B-Q8_0.gguf"
MTP = f"{MODEL_DIR}/mtp-Qwen4-35B-A3B-Q4_0.gguf"
CONTAINER = os.environ.get("BENCH_CONTAINER", "qwen4-bench")
PORT = int(os.environ.get("BENCH_PORT", "18080"))
BASE = f"http://127.0.0.1:{PORT}"
CUDA_IMAGE = os.environ.get("CUDA_IMAGE", "nvidia/cuda:13.2.0-devel-ubuntu24.04")

LONG = (
    "AI inference optimization balances VRAM capacity, memory bandwidth, compute, "
    "and quantization precision. " * 80
)
PROMPTS = {
    "short": "Explain in one sentence what a Mixture-of-Experts (MoE) model is.",
    "mid": LONG + "\n\nSummarize the core points of the text above in three sentences.",
}


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def stop():
    sh(["docker", "rm", "-f", CONTAINER])


def start(flags, timeout=900):
    stop()
    extra = ["--mmproj", MMPROJ] if os.environ.get("WITH_MMPROJ") == "1" else []
    cmd = [
        "docker", "run", "-d", "--name", CONTAINER, "--gpus", "all",
        "-p", f"{PORT}:{PORT}",
        "-v", f"{HOST_MODELS}:{HOST_MODELS}",
        "-v", f"{HOST_BUILD}:/build",
        CUDA_IMAGE,
        "/build/bin/llama-server", "-m", MODEL,
        "--host", "0.0.0.0", "--port", str(PORT), "--jinja", "--no-webui",
    ] + extra + flags
    r = sh(cmd)
    if r.returncode != 0:
        print("DOCKER RUN FAILED:", r.stderr[-800:])
        return False
    t0 = time.time()
    while time.time() - t0 < timeout:
        rc = sh(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER]).stdout.strip()
        if rc != "true":
            print("SERVER EXITED. LOG TAIL:")
            print(sh(["docker", "logs", "--tail", "30", CONTAINER]).stderr[-3000:])
            return False
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    print("HEALTH TIMEOUT")
    return False


def chat(prompt, max_tokens=128, timeout=900):
    body = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "seed": 42,
        "stream": True,
        "cache_prompt": False,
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
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            d = json.loads(payload)
            if d.get("usage"):
                usage = d["usage"]
            ch = d.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    chunks += 1
                    if first is None:
                        first = time.time()
    t_end = time.time()
    pt = (usage or {}).get("prompt_tokens", 0)
    ct = (usage or {}).get("completion_tokens", chunks)
    ttft = (first - t0) if first else float("nan")
    gen_time = t_end - (first or t_end)
    tg = (ct - 1) / gen_time if gen_time > 0 else float("nan")
    pp = pt / ttft if ttft and ttft > 0 else float("nan")
    return dict(
        prompt_tokens=pt, completion_tokens=ct,
        ttft=ttft, total=t_end - t0, pp=pp, tg=tg,
    )


def run_suite(reps=3):
    out = {}
    for name, prompt in PROMPTS.items():
        chat(prompt, max_tokens=16, timeout=900)  # warmup
        rows = []
        for _ in range(reps):
            rows.append(chat(prompt, max_tokens=128 if name == "short" else 96, timeout=900))
        out[name] = {
            "prompt_tokens": rows[0]["prompt_tokens"],
            "completion_tokens": rows[0]["completion_tokens"],
            "ttft_s": round(statistics.median(r["ttft"] for r in rows), 3),
            "pp_tok_s": round(statistics.median(r["pp"] for r in rows), 1),
            "tg_tok_s": round(statistics.median(r["tg"] for r in rows), 1),
        }
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--" in args:
        i = args.index("--")
        name = args[0] if i else "config"
        flags = args[i + 1:]
    else:
        name = args[0] if args else "config"
        flags = args[1:]
    print(f"=== {name} ===")
    print("flags:", " ".join(flags))
    if not start(flags):
        print(json.dumps({"config": name, "ok": False}))
        sys.exit(1)
    try:
        res = run_suite()
        res["config"] = name
        res["flags"] = flags
        res["ok"] = True
        print(json.dumps(res, ensure_ascii=False))
    except Exception as e:
        print("CHAT ERROR", repr(e)[:500])
        print(json.dumps({"config": name, "ok": False}, ensure_ascii=False))
    finally:
        log = sh(["docker", "logs", "--tail", "6", CONTAINER])
        print("--- server log tail ---")
        print((log.stdout + log.stderr)[-1200:])
        stop()
