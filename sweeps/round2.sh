#!/bin/bash
set -u
cd /root/qwen4-tune
B=(-ngl 999 -c 32768 -fa on -t 16 -b 2048 -ub 512 -np 1)
MD=/root/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
MTP=(-md $MD --spec-type draft-mtp --spec-draft-n-max 3)
MTP2=(-md $MD --spec-type draft-mtp --spec-draft-n-max 2)
MTP4=(-md $MD --spec-type draft-mtp --spec-draft-n-max 4)
MTP5=(-md $MD --spec-type draft-mtp --spec-draft-n-max 5)
run(){ local name="$1"; shift; echo "===== $name ====="; python3 bench.py "$name" -- "$@" 2>&1 | grep -E '^\{|SERVER EXITED|DOCKER RUN FAILED|HEALTH TIMEOUT'; }
run M1_cache8g_mtp      "${B[@]}" -cmoe --moe-cache-mib 8192 "${MTP[@]}"
run M2_cache9g_mtp      "${B[@]}" -cmoe --moe-cache-mib 9216 "${MTP[@]}"
run M3_cache7g_mtp      "${B[@]}" -cmoe --moe-cache-mib 7168 "${MTP[@]}"
run M4_c8_mtp_nmax2     "${B[@]}" -cmoe --moe-cache-mib 8192 "${MTP2[@]}"
run M5_c8_mtp_nmax4     "${B[@]}" -cmoe --moe-cache-mib 8192 "${MTP4[@]}"
run M6_c8_mtp_ub1024    -ngl 999 -c 32768 -fa on -t 16 -b 4096 -ub 1024 -np 1 -cmoe --moe-cache-mib 8192 "${MTP[@]}"
run M7_c8_mtp_t24       -ngl 999 -c 32768 -fa on -t 24 -b 2048 -ub 512 -np 1 -cmoe --moe-cache-mib 8192 "${MTP[@]}"
run M8_ncmoe30_mc3g_mtp "${B[@]}" -ncmoe 30 --moe-cache-mib 3072 "${MTP[@]}"
run M9_ncmoe28_mc2g_mtp "${B[@]}" -ncmoe 28 --moe-cache-mib 2048 "${MTP[@]}"
run M10_c8_mtp_nmax5    "${B[@]}" -cmoe --moe-cache-mib 8192 "${MTP5[@]}"
