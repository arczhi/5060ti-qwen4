<h1 align="center">5060ti-qwen4</h1>

<p align="center"><b>Qwen4-35B-A3B on an RTX 5060 Ti, 16 GB.</b><br>
One model, one consumer GPU, measured on that machine.</p>

This repository is the deployment and measurement harness for running
**Qwen4-35B-A3B** on a single **RTX 5060 Ti 16 GB**. It is not a general
inference engine. The only configuration built, run and measured here is the one
described below.

The stack is upstream [llama.cpp](https://github.com/ggml-org/llama.cpp) with its
native `qwen4` support (merged 2026-12-03, commit `56354d9`), a Q4_K_M GGUF, a
10 GiB GPU cache for hot MoE experts, a q8_0 KV cache, the model's MTP head for
speculative decoding, and the 20B PLE n-gram table streamed from NVMe on demand.

## Headline numbers

| Metric | Value |
|---|---:|
| Decode, short prompt (41 tokens) | **132 tok/s** |
| Decode, 1,477-token prompt | **125 tok/s** |
| Cold prefill, 1,477-token prompt | **1,301 tok/s** |
| Context length | 65,536 tokens |
| TTFT after a 2.9k-token prefix-cache hit | **0.04 s** |
| VRAM used | 15.4 / 16.3 GB |
| Weights on disk | 32.9 GB (Q4_K_M) |
| Estimated GPU memory read per MTP cycle | ~4.2 GB |
| Estimated effective bandwidth | ~240 GB/s, ~54% of 448 GB/s |

Vision is supported by adding the Q8_0 projector; it costs about 10% of decode
rate (see [Multimodal](#multimodal)).

## The machine

| | |
|---|---|
| GPU | NVIDIA RTX 5060 Ti 16 GB (Blackwell, SM 120, 128-bit GDDR7, 448 GB/s) |
| CPU | AMD Ryzen 9 9950X, 16 cores / 32 threads |
| RAM | 29 GiB |
| OS | Ubuntu, NVIDIA driver 595.71, CUDA 13.2 |
| Disk | 467 GB NVMe |

## The model

| | |
|---|---|
| Model | Qwen4-35B-A3B |
| Parameters | 35B total, 3B active per token, 40 layers, 256 routed experts, top-8 |
| Extra parameters | 20B PLE n-gram embedding table, 2B MTP head |
| Attention | Hybrid: 30 Gated DeltaNet layers + 10 full-attention layers (3:1) |
| Native context | 1,048,576 tokens |
| Quantization used | Q4_K_M, 32.9 GB |
| Vision projector | Q8_0, 0.61 GB |
| MTP sidecar | Q4_0, 1.09 GB (a Q8_0 sidecar also exists) |

The hybrid attention matters: only 10 of 40 layers keep a KV cache, so a 64k
context costs about 0.67 GB with q8_0 KV instead of several gigabytes.

## Why not vLLM

vLLM 0.35.0rc1 (nightly) recognizes the architecture (`Qwen4MoeForConditionalGeneration`
maps to `vllm.models.qwen4_exp`), and was installed and verified on this machine.
The problem is capacity, not support:

| Checkpoint | GPU-resident weights | Host memory | Fits 16 GB? |
|---|---:|---:|---|
| BF16 | 72.7 GB | 41 GB | No |
| FP8 | 39.7 GB | 20.5 GB (N-gram table) | No |
| NVFP4 (community) | ~46 GB total |  -  | No |

The official recipe targets an H200 or a datacenter Blackwell part. A 16 GB
consumer GPU cannot hold the weights, and the machine has 29 GiB of RAM, so CPU
offload does not close the gap either. llama.cpp wins here because it can split
MoE experts between VRAM and system RAM, keep only hot experts in a GPU cache,
and read the PLE table from disk on demand.

## quick start

Prerequisites: the model files, a CUDA build of llama.cpp, and Docker with the
NVIDIA container runtime.

```bash
cd 5060ti-qwen4
python3 bench.py final_text -- \
  -ngl 999 -c 65536 -fa on -t 16 -b 2048 -ub 512 -np 1 \
  -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 \
  -md /root/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2
```

Start a server:

```bash
bash scripts/start_text.sh      # text-optimized, 64k context, ~125 tok/s
bash scripts/start_vision.sh    # same plus the vision projector, ~10% slower
```

To launch it detached from the current shell (safe to close SSH), use the
background wrapper. It runs the chosen start script under `setsid` + `nohup`,
writes a log, and leaves the container under Docker's
`--restart unless-stopped` policy:

```bash
bash scripts/start_background.sh text
bash scripts/start_background.sh vision
docker rm -f qwen4-server       # stop
```

All scripts honour `MODELS`, `MODEL_DIR`, `LLAMA_BUILD`, `NAME`, `PORT` and
`CUDA_IMAGE` environment variables. The server exposes an OpenAI-compatible API:

```bash
curl http://localhost:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'
```

No API key is configured by default. Add `--api-key <key>` to the llama-server
arguments if the endpoint is reachable from an untrusted network.

## Building llama.cpp

`qwen4` support landed upstream on 2026-12-03 in
[ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626).
Build master or any commit after that:

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
docker run --rm --gpus all \
  -v "$PWD/llama.cpp:/src" -v "$PWD/llama.cpp/build:/build" \
  nvidia/cuda:13.2.0-devel-ubuntu24.04 \
  bash -c "apt-get update -qq && apt-get install -y -qq cmake ninja-build && \
    cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=OFF && \
    cmake --build /build -j 32 --target llama-server llama-cli llama-bench llama-mtmd-cli"
```

The build produces `/build/bin/llama-server`; the start scripts mount the build
directory into the same CUDA image so the binaries run against the CUDA 13
runtime they were linked with.

## Measurement method

`bench.py` sends OpenAI chat-completion requests with streaming enabled and
measures:

- **TTFT**  -  time from request to the first `content` or `reasoning_content` delta.
- **Prefill rate**  -  `prompt_tokens / TTFT`.
- **Decode rate**  -  `(completion_tokens - 1) / (total_time - TTFT)`.
- Median of three runs, `temperature=0.6`, `seed=42`, `cache_prompt=false`.
- Two prompts: a 41-token question and a ~1.5k-token document followed by a
  summarization request.

Prompt caching is disabled per request so that TTFT reflects cold prefill. In
normal use the server keeps and reuses the KV prefix; see below.

## What moved the needle

All numbers below come from the tuning sweeps in [`sweeps/`](sweeps/). They used
a different ~1.5k-token prompt, so absolute rates differ from the headline table
by a few percent; the ranking is what matters.

| Configuration | Decode (short) | Decode (~1.5k prompt) | Cold prefill |
|---|---:|---:|---:|
| **Final: 64k, cache 10 GiB, q8 KV, ub 512, MTP x2** | **137.5** | **127.5** | **1,375** |
| Same, 32k context | 137.0 | 127.8 | 1,375 |
| Expert cache 10.75 GiB | 133.6 | 121.2 | 1,275 |
| Expert cache 11 GiB | 133.7 | 121.9 | 1,294 |
| ubatch 128 | 133.8 | 129.4 | 637 |
| Vision + 32k, cache 9.5 GiB | 124.8 | 121.6 | 1,323 |
| Vision + 64k, cache 8.5 GiB | 121.2 | 113.4 | 1,193 |
| 128k context, cache 8.5 GiB | 104.4 | 109.4 | 1,196 |
| 256k context, cache 6 GiB | 92.7 | 96.8 | 979 |
| Static split, 24 layers on CPU (`-ncmoe 24` + 2 GiB cache) | 67.4 | 66.1 | 1,362 |
| All experts in system RAM (`-cmoe`, no cache) | 48.4 | 49.1 | 735 |
| KV cache in system RAM (`-nkvo`) | 18.8 | 19.7 | 989 |

What the sweep showed:

1. **A GPU hot-expert cache is the single biggest lever.** On this model the
   expert weights are about 18 GB; a 10 GiB cache covers the hot set and lifts
   decode from 49 tok/s to 127 tok/s. Static `-ncmoe` splits are much worse
   because they pin the wrong layers.
2. **MTP speculative decoding is worth 30-40%.** Two draft tokens is the best
   point: one is too little, three or more lowers acceptance and throughput.
   An MTP sidecar on the CPU instead of the GPU costs more than it saves.
3. **KV quantization to q8_0 is a small win.** Putting KV in system RAM is
   catastrophic (19.7 tok/s): every decode step then reads the full KV over the
   slow path.
4. **ubatch 512 is the balance point.** 128 gives the highest decode rate but
   halves prefill; 1024 improves prefill further but leaves too little VRAM for
   the expert cache at high cache sizes.
5. **64k context is effectively free.** 32k and 64k decode rates are identical,
   because 30 of 40 layers are linear attention with a constant-size state.

## Bandwidth accounting

The RTX 5060 Ti's memory bandwidth is 448 GB/s. A decode cycle with two MTP
draft tokens reads roughly:

- target model, verify pass: **~2.0 GB** of active weights (attention, GDN,
  hyper-connections, shared expert, LM head, plus the union of routed experts
  for the verified rows);
- MTP draft module, two passes: **2 x 1.09 GB = 2.2 GB**;
- total: **~4.2 GB per cycle**, yielding `mean len ~ 2.2` accepted tokens.

At 125 tok/s that is about 57 cycles/s, or **~240 GB/s of effective bandwidth  - 
about 54% of the chip's 448 GB/s**. The remaining gap is not a saturated memory
bus: it is the share of active experts that miss the 10 GiB cache and are read
from system RAM over the CPU memory bus and PCIe. Closing it would require more
VRAM (or a smaller quantization such as Q3_K_M, at a quality cost).

## Prefix caching

llama-server keeps prompt KV in its slot and reuses the longest matching prefix;
`--cache-reuse 256` also enables reuse of partial chunks via KV shifting. With a
2.9k-token document:

| Request | TTFT |
|---|---:|
| First request, cold | 4.05 s |
| Identical prompt again | **0.04 s** |
| Same prefix, different tail | 0.53 s |
| Identical prompt, `cache_prompt=false` | 2.19 s |

This is why a fixed system prompt or a long document that is queried repeatedly
is effectively free after the first pass. `prefill_cache.py` reproduces the
table.

## Long context and the heterogeneous layout

The model is split across three memory tiers:

1. **VRAM**  -  attention, GDN, hyper-connections, shared expert, LM head, the
   vision projector (optional), the q8_0 KV cache, and a 10 GiB hot-expert
   cache.
2. **System RAM**  -  the remaining expert weights, read on cache misses.
3. **NVMe**  -  the 20B PLE n-gram table (~11 GB in Q4), streamed row by row via
   `--lazy-mode auto` and mmap.

Measured context limits with this layout:

| Context | Expert cache | Decode (~1.5k prompt) |
|---|---:|---:|
| 64k | 10 GiB | 127.5 tok/s |
| 128k | 8.5 GiB | 109.4 tok/s |
| 256k | 6 GiB | 96.8 tok/s |

A KV cache in system RAM (`-nkvo`) was measured at 19.7 tok/s and is not
recommended for interactive use.

## Multimodal

Adding the Q8_0 projector (`--mmproj`) costs VRAM: the expert cache has to drop
from 10 GiB to 8.5 GiB. The measured decode rate is **121.5 tok/s** for a short prompt and **122.1 tok/s** at 1,477 tokens (cold prefill 1,169 tok/s). The
vision path is verified by `vision_test.py`, which draws a red square, a blue
circle and a black rectangle containing the word `QWEN4`; the model describes
all three and reads the text correctly.

## On MFlashKV and SSD-resident KV

[MFlashKV](https://github.com/MiniMax-AI/MFlashKV) is an interesting idea  -  GPU
kernels reading and writing 4 KiB blocks directly on NVMe over RoCEv2  -  but it is
a low-level block transport, not a KV manager, and it does not apply here:

- It requires a Hopper-or-newer datacenter GPU with GPUDirect RDMA, a RoCEv2
  NIC supported by DOCA GPUNetIO, and a dedicated NVMe controller taken over
  exclusively by its kernel module (filesystems unmounted).
- This machine has a consumer RTX 5060 Ti, a Realtek 5GbE NIC, and a single
  system NVMe.
- More importantly, the bottleneck for Qwen4 is not KV: hybrid attention keeps
  the 64k KV at ~0.67 GB. Putting KV on the CPU already drops decode to
  19.7 tok/s; SSD-resident KV would be slower still.

The useful heterogeneous split for this model is the one above: PLE table on
NVMe, experts in RAM plus a VRAM hot cache, KV in VRAM.

## Repository layout

```
bench.py              single-request latency benchmark
prefill_cache.py      prefix-cache TTFT demonstration
vision_test.py        vision-path smoke test (needs Pillow)
scripts/              start_text.sh, start_vision.sh
sweeps/               historical tuning rounds and their README
results/              benchmark summary (CSV)
```

## Reproduce

The reported numbers come from `bench.py` on the machine described above with
the exact flags in `scripts/start_text.sh`, NVIDIA driver 595.71, CUDA 13.2, and
llama.cpp commit `56354d9`. Expect differences if any of those change: MoE
expert routing, MTP acceptance and prompt content all move the decode rate by a
few percent.

## License

Apache-2.0. See [LICENSE](LICENSE).
