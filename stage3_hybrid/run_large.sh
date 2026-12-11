#!/bin/bash
# N = 840, K = 40: 20 MPI-процессов по 8 нитей OpenMP на одном узле c2
# (процесс занимает ядро, 8 нитей — 8 аппаратных нитей ядра).

P=3.14159265358979323846
mkdir -p results_large

bsub <<EOF2
#BSUB -J hyb_840
#BSUB -n 20
#BSUB -W 00:30
#BSUB -x
#BSUB -m "polus-c2-ib"
#BSUB -R "span[ptile=20] affinity[core(1)]"
#BSUB -o results_large/hyb_840.%J.out
#BSUB -e results_large/hyb_840.%J.err
export OMP_NUM_THREADS=8
for L in 1 $P; do
    for rep in 1 2 3; do
        mpiexec ./wave_hybrid \$L \$L \$L 840 0 40
    done
done
EOF2
