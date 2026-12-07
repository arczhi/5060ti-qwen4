#!/bin/bash
set -u
cd /root/qwen4-tune
D=/root/models/Qwen4-35B-A3B-GGUF
M2=(-md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 2)
M1=(-md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 1)
M3=(-md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3)
run(){ local name="$1"; shift; echo "===== $name ====="; python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|CHAT ERROR|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
run Q1_c10752_kv8_ub256    -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 256  -np 1 -cmoe --moe-cache-mib 10752 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run Q2_c11264_kv8_ub256    -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 256  -np 1 -cmoe --moe-cache-mib 11264 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run Q3_c10_kv8_nmax1       -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M1[@]}"
run Q4_c10_kv8_nmax3       -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M3[@]}"
run Q5_c11264_kv8_draftcpu -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 11264 -ctk q8_0 -ctv q8_0 --spec-draft-ngl 0 "${M2[@]}"
run Q6_c10752_kv8_ub128    -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 128  -np 1 -cmoe --moe-cache-mib 10752 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run Q7_c10_c64k_ub1024     -ngl 999 -c 65536 -fa on -t 16 -b 4096 -ub 1024 -np 1 -cmoe --moe-cache-mib 10240 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run Q8_ncmoe24_mc3g_n2     -ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512  -np 1 -ncmoe 24 --moe-cache-mib 3072 -ctk q8_0 -ctv q8_0 "${M2[@]}"
run Q9_c10752_kv8_c64k     -ngl 999 -c 65536 -fa on -t 16 -b 2048 -ub 512  -np 1 -cmoe --moe-cache-mib 10752 -ctk q8_0 -ctv q8_0 "${M2[@]}"
