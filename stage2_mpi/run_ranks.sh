#!/bin/bash
# Диагностика: время вычислений и обменов каждого процесса (wave_mpi_ranks, make ranks),
# узел c2, привязка процесса к ядру. 20 процессов: N = 840 (K = 40) и N = 512 (K = 20);
# 16 процессов: N = 840 (K = 40).

mkdir -p results_ranks

bsub <<'EOF2'
#BSUB -J mpi_ranks
#BSUB -n 20
#BSUB -W 00:20
#BSUB -x
#BSUB -m "polus-c2-ib"
#BSUB -R "span[ptile=20] affinity[core(1)]"
#BSUB -o results_ranks/mpi_ranks.%J.out
#BSUB -e results_ranks/mpi_ranks.%J.err
export OMP_NUM_THREADS=1
mpiexec ./wave_mpi_ranks 1 1 1 840 0 40
mpiexec ./wave_mpi_ranks 1 1 1 512 0 20
mpiexec -n 16 ./wave_mpi_ranks 1 1 1 840 0 40
EOF2
