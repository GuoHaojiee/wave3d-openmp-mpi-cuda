#!/bin/bash

P=3.14159265358979323846
mkdir -p results

prev=""
for cfg in 1:1 2:1 2:2 4:2; do
    p=${cfg%:*}
    nodes=${cfg#*:}
    ppn=$((p/nodes))
    dep=""
    if [ -n "$prev" ]; then dep="#BSUB -w \"ended($prev)\""; fi

    out=$(bsub <<EOF2
#BSUB -J cuda_${p}_${nodes}

#BSUB -n $p
#BSUB -W 00:30
#BSUB -x
#BSUB -m "polus-c2-ib polus-c3-ib polus-c4-ib"
#BSUB -R "span[ptile=$ppn] affinity[core(1)]"
#BSUB -gpu "num=$ppn"
#BSUB -o results/cuda_${p}_${nodes}.%J.out
#BSUB -e results/cuda_${p}_${nodes}.%J.err
echo "# MPI processes per node:"
mpiexec hostname | sort | uniq -c
for L in 1 $P; do
    for N in 128 256 512; do
        for ov in 0 1; do
            for rep in 1 2 3; do
                mpiexec ./gpu_run.sh \$L \$L \$L \$N 0 \$ov
            done
        done
    done
done
EOF2
)
    echo "$out"
    prev=$(echo "$out" | grep -o '<[0-9]*>' | head -1 | tr -d '<>')
done
