#!/bin/bash

P=3.14159265358979323846
mkdir -p results

prev=""
for p in 1 4 8 16 32; do
    dep=""
    if [ -n "$prev" ]; then dep="#BSUB -w \"ended($prev)\""; fi
    ptile=$((p/2))
    hosts="polus-c2-ib polus-c3-ib"
    if [ $p -eq 1 ]; then ptile=1; hosts="polus-c3-ib"; fi

    out=$(bsub <<EOF
#BSUB -J mpi_$p
$dep
#BSUB -n $p
#BSUB -W 00:30
#BSUB -x
#BSUB -m "$hosts"
#BSUB -R "span[ptile=$ptile] affinity[core(1)]"
#BSUB -o results/mpi_$p.%J.out
#BSUB -e results/mpi_$p.%J.err
for L in 1 $P; do
    for N in 128 256 512; do
        mpiexec ./wave_mpi \$L \$L \$L \$N
    done
done
EOF
)
    echo "$out"
    prev=$(echo "$out" | grep -o '<[0-9]*>' | head -1 | tr -d '<>')
done
