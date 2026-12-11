#!/bin/bash
# N = 840, K = 40, весь узел c2: 20 нитей (по 10 на процессор, по нити на ядро)
# и 160 нитей (все аппаратные нити узла, по 8 на ядро).

P=3.14159265358979323846
mkdir -p results_large

places=""
for c in $(seq 0 9); do places="$places,{$((c*8))}"; done
for c in $(seq 0 9); do places="$places,{$((80+c*8))}"; done
places=${places#,}

bsub <<EOF2
#BSUB -J omp_840
#BSUB -W 00:30
#BSUB -x
#BSUB -m "polus-c2-ib"
#BSUB -R "affinity[core(20)]"
#BSUB -o results_large/omp_840.%J.out
#BSUB -e results_large/omp_840.%J.err
export OMP_PROC_BIND=close

export OMP_NUM_THREADS=20
export OMP_PLACES="$places"
echo "# OMP_NUM_THREADS=20 OMP_PLACES=$places"
for L in 1 $P; do
    for rep in 1 2 3; do
        ./wave \$L \$L \$L 840 40
    done
done

export OMP_NUM_THREADS=160
export OMP_PLACES=threads
echo "# OMP_NUM_THREADS=160 OMP_PLACES=threads"
for L in 1 $P; do
    for rep in 1 2 3; do
        ./wave \$L \$L \$L 840 40
    done
done
EOF2
