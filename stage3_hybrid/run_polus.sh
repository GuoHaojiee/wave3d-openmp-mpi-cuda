#!/bin/bash

P=3.14159265358979323846
mkdir -p results

prev=""
for pt in 1:1 1:4 2:4 4:4 8:4 4:2 8:2; do
    p=${pt%:*}
    t=${pt#*:}
    dep=""
    if [ -n "$prev" ]; then dep="#BSUB -w \"ended($prev)\""; fi
    ptile=$((p/2))
    hosts="polus-c2-ib polus-c3-ib"
    if [ $p -eq 1 ]; then ptile=1; hosts="polus-c3-ib"; fi

    out=$(bsub <<EOF
#BSUB -J hyb_${p}x${t}
$dep
#BSUB -n $p
#BSUB -W 00:30
#BSUB -x
#BSUB -m "$hosts"
#BSUB -R "span[ptile=$ptile] affinity[core($t)]"
#BSUB -o results/hyb_${p}x${t}.%J.out
#BSUB -e results/hyb_${p}x${t}.%J.err
export OMP_NUM_THREADS=$t
echo "# MPI processes per node:"
mpiexec hostname | sort | uniq -c
for L in 1 $P; do
    for N in 128 256 512; do
        mpiexec ./wave_hybrid \$L \$L \$L \$N
    done
done
EOF
)
    echo "$out"
    prev=$(echo "$out" | grep -o '<[0-9]*>' | head -1 | tr -d '<>')
done
