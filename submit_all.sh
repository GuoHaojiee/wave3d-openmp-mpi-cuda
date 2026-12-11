#!/bin/bash
# Сборка всех версий и постановка в очередь всех расчётов (запускать из корня проекта
# после "module load SpectrumMPI").
set -e
(cd stage0_serial && make && bash run_polus.sh)
(cd stage1_openmp && make && bash run_large.sh)
(cd stage2_mpi && make && bash run_large.sh)
(cd stage3_hybrid && make && bash run_large.sh)
(cd stage4_cuda && make && bash run_polus.sh)
