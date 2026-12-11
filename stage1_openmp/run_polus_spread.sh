#!/bin/bash

P=3.14159265358979323846
mkdir -p results_spread

prev=""
for t in 1 2 4 8 16 20; do
    places=""
    for c in $(seq 0 $((t-t/2-1))); do places="$places,{$((c*8))}"; done
    for c in $(seq 0 $((t/2-1))); do places="$places,{$((80+c*8))}"; done
    places=${places#,}

    dep=""
    if [ -n "$prev" ]; then dep="#BSUB -w \"ended($prev)\""; fi

    out=$(bsub <<EOF
#BSUB -J omp_spread_$t
$dep
#BSUB -W 00:30
#BSUB -m "polus-c2-ib"
#BSUB -R "affinity[core(20)]"
#BSUB -o results_spread/omp_$t.%J.out
#BSUB -e results_spread/omp_$t.%J.err
export OMP_NUM_THREADS=$t
export OMP_PLACES="$places"
export OMP_PROC_BIND=close
echo "# OMP_PLACES=$places"
./check_bind | sort -n -k3
for L in 1 $P; do
    for N in 128 256 512; do
        for rep in 1 2 3; do
            ./wave \$L \$L \$L \$N
        done
    done
done
EOF
)
    echo "$out"
    prev=$(echo "$out" | grep -o '<[0-9]*>' | head -1 | tr -d '<>')
done
