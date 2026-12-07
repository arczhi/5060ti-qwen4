#!/bin/bash
set -u
cd /root/qwen4-tune
MD=/root/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
MTP2=(-md $MD --spec-type draft-mtp --spec-draft-n-max 2)
B3=(-ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 9216)
run(){ local name="$1"; shift; echo "===== $name ====="; python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
runv(){ local name="$1"; shift; echo "===== $name ====="; WITH_MMPROJ=1 python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
run N1_c9_n2          "${B3[@]}" "${MTP2[@]}"
run N2_c10_n2         -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 "${MTP2[@]}"
run N3_c9_n2_ub1024   -ngl 999 -c 32768 -fa on -t 16 -b 4096 -ub 1024 -np 1 -cmoe --moe-cache-mib 9216 "${MTP2[@]}"
run N4_c9_n2_t24      -ngl 999 -c 32768 -fa on -t 24 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 9216 "${MTP2[@]}"
run N5_c10_n2_c16k    -ngl 999 -c 16384 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 "${MTP2[@]}"
run N6_c9_n2_c8k      -ngl 999 -c 8192  -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 9216 "${MTP2[@]}"
runv N7_c9_n2_mmproj  -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 9216 "${MTP2[@]}"
runv N8_c8_n2_mmproj  -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 8192 "${MTP2[@]}"
runv N9_c7_n2_mmproj  -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 7168 "${MTP2[@]}"
