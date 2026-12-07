#!/bin/bash
set -u
cd /root/qwen4-tune
B=(-ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1)
MTP=(-md /root/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3)
run(){ local name="$1"; shift; echo "===== $name ====="; python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
run A2_cpu_moe_np1      "${B[@]}" -cmoe
run B_ncmoe24           "${B[@]}" -ncmoe 24
run C_ncmoe20           "${B[@]}" -ncmoe 20
run D_ncmoe16           "${B[@]}" -ncmoe 16
run E_moecache8g        "${B[@]}" -cmoe --moe-cache-mib 8192
run F_ncmoe24_mc2g      "${B[@]}" -ncmoe 24 --moe-cache-mib 2048
run G_ncmoe20_mtp       "${B[@]}" -ncmoe 20 "${MTP[@]}"
run H_ncmoe20_kv8       "${B[@]}" -ncmoe 20 -ctk q8_0 -ctv q8_0
run I_ncmoe20_t8        -ngl 999 -c 32768 -fa on -t 8  -b 2048 -ub 512 -np 1 -ncmoe 20
run J_ncmoe20_t24       -ngl 999 -c 32768 -fa on -t 24 -b 2048 -ub 512 -np 1 -ncmoe 20
run K_cpu_moe_loadnone  "${B[@]}" -cmoe --load-mode none
run L_ncmoe20_ub1024    -ngl 999 -c 32768 -fa on -t 16 -b 4096 -ub 1024 -np 1 -ncmoe 20
