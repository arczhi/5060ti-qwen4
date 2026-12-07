#!/bin/bash
set -u
cd /root/qwen4-tune
D=/root/models/Qwen4-35B-A3B-GGUF
M2=(-md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 2)
run(){ local name="$1"; shift; echo "===== $name ====="; python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|CHAT ERROR|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
runv(){ local name="$1"; shift; echo "===== $name ====="; WITH_MMPROJ=1 python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|CHAT ERROR|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
run P1_c10_kv8        -ngl 999 -c 32768  -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run P2_c10_share05    -ngl 999 -c 32768  -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10240 --moe-cache-cpu-share 0.5 "${M2[@]}"
run P3_c10_share10    -ngl 999 -c 32768  -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10240 --moe-cache-cpu-share 1.0 "${M2[@]}"
run P4_c10_pmin06     -ngl 999 -c 32768  -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10240 --spec-draft-p-min 0.6 "${M2[@]}"
run P5_c10_ub2048     -ngl 999 -c 32768  -fa on -t 16 -b 8192 -ub 2048 -np 1 -cmoe --moe-cache-mib 10240 "${M2[@]}"
run P6_c64k_kv8       -ngl 999 -c 65536  -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run P7_c128k_kv8      -ngl 999 -c 131072 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 9216  -ctk q8_0 -ctv q8_0 "${M2[@]}"
run P8_c128k_nkvo     -ngl 999 -c 131072 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10240 -nkvo "${M2[@]}"
run P9_c256k_nkvo_kv8 -ngl 999 -c 262144 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10240 -nkvo -ctk q8_0 -ctv q8_0 "${M2[@]}"
runv P10_vision_ub1024 -ngl 999 -c 32768 -fa on -t 16 -b 4096 -ub 1024 -np 1 -cmoe --moe-cache-mib 9728 "${M2[@]}"
