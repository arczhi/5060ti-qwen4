#!/bin/bash
set -u
cd /root/qwen4-tune
D=/root/models/Qwen4-35B-A3B-GGUF
M2=(-md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 2)
run(){ local name="$1"; shift; echo "===== $name ====="; python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|CHAT ERROR|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
run F4b_c64k_c10240  -ngl 999 -c 65536 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run F4c_c64k_c10240  -ngl 999 -c 65536 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run F8_c32k_c10240   -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run F9_c64k_c10752   -ngl 999 -c 65536 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10752 -ctk q8_0 -ctv q8_0 "${M2[@]}"
