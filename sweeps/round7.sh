#!/bin/bash
set -u
cd /root/qwen4-tune
D=/root/models/Qwen4-35B-A3B-GGUF
M2=(-md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 2)
run(){ local name="$1"; shift; echo "===== $name ====="; python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|CHAT ERROR|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
runv(){ local name="$1"; shift; echo "===== $name ====="; WITH_MMPROJ=1 python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|CHAT ERROR|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
run S1_c10752_kv8_ub512  -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10752 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run S2_c11008_kv8_ub512  -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 11008 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run S3_c11264_kv8_ub128  -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 128  -np 1 -cmoe --moe-cache-mib 11264 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run S4_c11008_kv8_ub256  -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 256  -np 1 -cmoe --moe-cache-mib 11008 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run S5_c10752_kv8_ub1024 -ngl 999 -c 32768 -fa on -t 16 -b 4096 -ub 1024 -np 1 -cmoe --moe-cache-mib 10752 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run S6_ncmoe20_mtp2_ub512 -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -ncmoe 20 "${M2[@]}"
run S7_c64k_c10240_ub512 -ngl 999 -c 65536 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M2[@]}"
runv S8_vision_c64k_c8704 -ngl 999 -c 65536 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 8704 -ctk q8_0 -ctv q8_0 "${M2[@]}"
