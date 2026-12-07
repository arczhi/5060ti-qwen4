#!/bin/bash
set -u
cd /root/qwen4-tune
D=/root/models/Qwen4-35B-A3B-GGUF
M2=(-md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 2)
run(){ local name="$1"; shift; echo "===== $name ====="; python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|CHAT ERROR|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
runv(){ local name="$1"; shift; echo "===== $name ====="; WITH_MMPROJ=1 python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|CHAT ERROR|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
run T1_c11008_rep       -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 11008 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run T2_c11136           -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 11136 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run T3_c128k_c8704      -ngl 999 -c 131072 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 8704 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run T4_c256k_c6144      -ngl 999 -c 262144 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 6144 -ctk q8_0 -ctv q8_0 "${M2[@]}"
runv T5_vision_32k_c10240 -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M2[@]}"
runv T6_vision_32k_c9728  -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 9728 -ctk q8_0 -ctv q8_0 "${M2[@]}"
