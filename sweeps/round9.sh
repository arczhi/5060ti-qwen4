#!/bin/bash
set -u
cd /root/qwen4-tune
D=/root/models/Qwen4-35B-A3B-GGUF
M2=(-md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 2)
run(){ local name="$1"; shift; echo "===== $name ====="; python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|CHAT ERROR|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
runv(){ local name="$1"; shift; echo "===== $name ====="; WITH_MMPROJ=1 python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|CHAT ERROR|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
run F1_c11008_ub512       -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 11008 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run F1b_c11008_ub512      -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 11008 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run F2_c10752_ub512       -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10752 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run F3_c11008_ub1024      -ngl 999 -c 32768 -fa on -t 16 -b 4096 -ub 1024 -np 1 -cmoe --moe-cache-mib 11008 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run F4_c64k_c10240_ub512  -ngl 999 -c 65536 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run F5_c11008_ub128       -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 128  -np 1 -cmoe --moe-cache-mib 11008 -ctk q8_0 -ctv q8_0 "${M2[@]}"
runv F6_vision_c9728_32k  -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 9728 -ctk q8_0 -ctv q8_0 "${M2[@]}"
runv F7_vision_c8704_64k  -ngl 999 -c 65536 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 8704 -ctk q8_0 -ctv q8_0 "${M2[@]}"
