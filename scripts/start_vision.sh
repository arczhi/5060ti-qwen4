#!/usr/bin/env bash
# Qwen4-35B-A3B multimodal configuration: same as start_text.sh plus the vision
# projector. The expert cache is reduced to 8.5 GiB to make room for the projector.
# Measured on an RTX 5060 Ti 16GB; see README.md.
set -euo pipefail

MODELS=${MODELS:-/root/models}
MODEL_DIR=${MODEL_DIR:-$MODELS/Qwen4-35B-A3B-GGUF}
LLAMA_BUILD=${LLAMA_BUILD:-/root/llama.cpp-qwen4/build}
NAME=${NAME:-qwen4-server}
PORT=${PORT:-18080}
IMAGE=${CUDA_IMAGE:-nvidia/cuda:13.2.0-devel-ubuntu24.04}

docker rm -f "$NAME" 2>/dev/null || true
docker run -d --restart unless-stopped --name "$NAME" --gpus all -p "${PORT}:${PORT}" \
  -v "$MODELS:$MODELS" -v "$LLAMA_BUILD:/build" \
  "$IMAGE" \
  /build/bin/llama-server \
  -m "$MODEL_DIR/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" \
  --mmproj "$MODEL_DIR/mmproj-Qwen4-35B-A3B-Q8_0.gguf" \
  -md "$MODEL_DIR/mtp-Qwen4-35B-A3B-Q4_0.gguf" --spec-type draft-mtp --spec-draft-n-max 2 \
  -ngl 999 -c 65536 -fa on -t 16 -b 2048 -ub 512 -np 1 \
  -cmoe --moe-cache-mib 8704 -ctk q8_0 -ctv q8_0 \
  --cache-reuse 256 --jinja --no-webui \
  --host 0.0.0.0 --port "$PORT" --alias qwen4-35b-a3b
