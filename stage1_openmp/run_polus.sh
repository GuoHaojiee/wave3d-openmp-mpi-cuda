#!/bin/bash

P=3.14159265358979323846
mkdir -p results

prev=""
for t in 1 2 4 8 16 20; do
    dep=""
    if [ -n "$prev" ]; then dep="#BSUB -w \"ended($prev)\""; fi

    out=$(bsub <<EOF
#BSUB -J omp_$t
$dep
#BSUB -W 00:30
#BSUB -x
#BSUB -m "polus-c2-ib"
#BSUB -o results/omp_$t.%J.out
#BSUB -e results/omp_$t.%J.err
#BSUB -R "affinity[core($t)]"
export OMP_NUM_THREADS=$t
for L in 1 $P; do
    for N in 128 256 512; do
        /polusfs/lsf/openmp/launchOpenMP.py ./wave \$L \$L \$L \$N
    done
done
EOF
)
    echo "$out"
    prev=$(echo "$out" | grep -o '<[0-9]*>' | head -1 | tr -d '<>')
done
