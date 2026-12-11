#!/bin/bash
# Сбор строк результатов всех новых расчётов в один файл all_results.txt
for f in stage0_serial/results/*.out stage1_openmp/results_large/*.out stage2_mpi/results_large/*.out \
         stage3_hybrid/results_large/*.out stage4_cuda/results/*.out; do
    [ -f "$f" ] || continue
    echo "### $f"
    grep -E "^(Lx=|# )" "$f"
done > all_results.txt
for f in stage*/results*/*.err; do
    [ -s "$f" ] && { echo "### $f"; head -5 "$f"; }
done > all_errors.txt
wc -l all_results.txt all_errors.txt
