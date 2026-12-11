#!/bin/bash

P=3.14159265358979323846
mkdir -p results_128_16

prev=""
for ptile in 8 16; do
    for rep in 1 2 3 4 5; do
        dep=""
        if [ -n "$prev" ]; then dep="#BSUB -w \"ended($prev)\""; fi

        out=$(bsub <<EOF
#BSUB -J mpi16_p${ptile}_$rep
$dep
#BSUB -n 16
#BSUB -W 00:10
#BSUB -m "polus-c2-ib polus-c3-ib"
#BSUB -R "span[ptile=$ptile] affinity[core(1)]"
#BSUB -o results_128_16/ptile${ptile}_$rep.%J.out
#BSUB -e results_128_16/ptile${ptile}_$rep.%J.err
echo "# ptile=$ptile rep=$rep"
mpiexec hostname | sort | uniq -c
for L in 1 $P; do
    mpiexec ./wave_mpi \$L \$L \$L 128
done
EOF
)
        echo "$out"
        prev=$(echo "$out" | grep -o '<[0-9]*>' | head -1 | tr -d '<>')
    done
done
