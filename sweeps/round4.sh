#!/bin/bash
set -u
cd /root/qwen4-tune
D=/root/models/Qwen4-35B-A3B-GGUF
M2Q4=(-md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 2)
M2Q8=(-md $D/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2)
run(){ local name="$1"; shift; echo "===== $name ====="; python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
runv(){ local name="$1"; shift; echo "===== $name ====="; WITH_MMPROJ=1 python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
run O1_c10_n2          -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 "${M2Q4[@]}"
run O2_c11_kv8_n2      -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 11264 -ctk q8_0 -ctv q8_0 "${M2Q4[@]}"
run O3_c10_ub1024_n2   -ngl 999 -c 32768 -fa on -t 16 -b 4096 -ub 1024 -np 1 -cmoe --moe-cache-mib 10240 "${M2Q4[@]}"
run O4_c10_mtpq8       -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 "${M2Q8[@]}"
runv O5_c10_mmproj     -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 "${M2Q4[@]}"
runv O6_c9728_mmproj   -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 9728 "${M2Q4[@]}"
runv O7_c10_mmproj_16k -ngl 999 -c 16384 -fa on -t 16 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 10240 "${M2Q4[@]}"
