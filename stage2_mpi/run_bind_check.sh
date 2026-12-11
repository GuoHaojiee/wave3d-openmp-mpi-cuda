#!/bin/bash
# Проверка привязки процессов при 20 MPI-процессах на одном узле (N = 840, K = 40, L = 1).
# bind_lsf — привязка средствами LSF (affinity[core(1)]), как в run_large.sh;
# bind_mpi — без affinity в LSF, привязка самим mpiexec: процесс на ядро (--bind-to core).
# Для каждого процесса выводится номер аппаратной нити, ядра и процессора (check_bind).

mkdir -p results_bind

for mode in lsf mpi; do
    if [ $mode = lsf ]; then
        req='span[ptile=20] affinity[core(1)]'
        run='mpiexec'
    else
        req='span[ptile=20]'
        run='mpiexec --map-by core --bind-to core --report-bindings'
    fi
    bsub <<EOF2
#BSUB -J bind_$mode
#BSUB -n 20
#BSUB -W 00:20
#BSUB -x
#BSUB -m "polus-c2-ib"
#BSUB -R "$req"
#BSUB -o results_bind/bind_$mode.%J.out
#BSUB -e results_bind/bind_$mode.%J.err
echo "# MPI: 20 x 1"
export OMP_NUM_THREADS=1
$run ../stage1_openmp/check_bind | sort -n -k5
for rep in 1 2; do
    $run ./wave_mpi 1 1 1 840 0 40
done
echo "# MPI+OpenMP: 20 x 8"
export OMP_NUM_THREADS=8
# число нитей на каждом ядре: количество, "core N socket S"
$run ../stage1_openmp/check_bind | awk '{print \$6, \$7, \$8, \$9}' | sort -n -k2 | uniq -c
for rep in 1 2; do
    $run ../stage3_hybrid/wave_hybrid 1 1 1 840 0 40
done
EOF2
done
