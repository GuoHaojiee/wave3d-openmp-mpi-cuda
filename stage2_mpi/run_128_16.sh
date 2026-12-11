#!/bin/bash

P=3.14159265358979323846
mkdir -p results_128_16

prev=""
for cfg in 8:0 8:1 16:0; do
    ptile=${cfg%:*}
    reorder=${cfg#*:}
    hosts="polus-c2-ib polus-c3-ib"
    if [ $ptile -eq 16 ]; then hosts="polus-c3-ib"; fi
    for rep in 1 2 3 4 5; do
        dep=""
        if [ -n "$prev" ]; then dep="#BSUB -w \"ended($prev)\""; fi

        out=$(bsub <<EOF2
#BSUB -J mpi16_p${ptile}_r${reorder}_$rep
$dep
#BSUB -n 16
#BSUB -W 00:10
#BSUB -x
#BSUB -m "$hosts"
#BSUB -R "span[ptile=$ptile] affinity[core(1)]"
#BSUB -o results_128_16/p${ptile}_r${reorder}_$rep.%J.out
#BSUB -e results_128_16/p${ptile}_r${reorder}_$rep.%J.err
echo "# ptile=$ptile reorder=$reorder rep=$rep"
mpiexec hostname | sort | uniq -c
for L in 1 $P; do
    mpiexec ./wave_mpi \$L \$L \$L 128 $reorder
done
EOF2
)
        echo "$out"
        prev=$(echo "$out" | grep -o '<[0-9]*>' | head -1 | tr -d '<>')
    done
done
