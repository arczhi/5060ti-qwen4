# Tuning rounds

Historical sweep scripts used to pick the final configuration. Every round calls
`bench.py` with a set of `llama-server` flags and prints one JSON line per
configuration (median of three runs, seed 42, prompt caching disabled).

They assume the model directory `/root/models/Qwen4-35B-A3B-GGUF` and the CUDA
build of llama.cpp at `/root/llama.cpp-qwen4/build`. See the top-level README for
the build instructions. Run them from the repository root, with the target
machine's GPU free.

| File | Question it answers |
|---|---|
| `sweep.sh` | Where should MoE experts live: CPU, GPU (static split), or a GPU hot-expert cache? |
| `round2.sh` | How do MTP draft depth and cache size combine? |
| `round3.sh` | Upper bounds for the expert cache, plus the first multimodal configs. |
| `round4.sh` | Cache boundary, MTP Q8_0 draft, vision + 32k/16k context. |
| `round5.sh` | KV placement (VRAM vs CPU), KV quantization, context length, prefix caching. |
| `round6.sh` | Decode vs prefill trade-off through ubatch size; static + dynamic cache mixes. |
| `round7.sh` | Cache boundary at 64k, static expert split for comparison. |
| `round8.sh` | Long context: 128k and 256k, vision at 64k. |
| `round9.sh` | Seeded validation of the final candidates. |
| `round10.sh` | Repeatability of the chosen 64k configuration. |

Key outcome: `--moe-cache-mib` (dynamic hot-expert cache) beats static
`-ncmoe` splits by a wide margin, MTP with two draft tokens gives the best
decode rate, and 64k context costs almost nothing because 30 of the 40 layers
use linear attention instead of KV-cached attention.
