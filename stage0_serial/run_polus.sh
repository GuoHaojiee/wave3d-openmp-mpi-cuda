#!/bin/bash
# Последовательная программа (без OpenMP и MPI) — база для ускорения и эффективности.
# 1) N = 128, 256, 512 (K = 20) на узлах c2 и c3 (на них выполнялись этапы 1–3);
# 2) N = 840 (K = 40) на узле c2 — сравнение всех версий на одном узле.

P=3.14159265358979323846
mkdir -p results

for host in c2 c3; do
bsub <<EOF2
#BSUB -J seq_$host
#BSUB -W 00:30
#BSUB -x
#BSUB -m "polus-$host-ib"
#BSUB -R "affinity[core(1)]"
#BSUB -o results/seq_$host.%J.out
#BSUB -e results/seq_$host.%J.err
for L in 1 $P; do
    for N in 128 256 512; do
        for rep in 1 2 3; do
            ./wave_seq \$L \$L \$L \$N
        done
    done
done
EOF2
done

bsub <<EOF2
#BSUB -J seq_840
#BSUB -W 00:30
#BSUB -x
#BSUB -m "polus-c2-ib"
#BSUB -R "affinity[core(1)]"
#BSUB -o results/seq_840.%J.out
#BSUB -e results/seq_840.%J.err
for L in 1 $P; do
    ./wave_seq \$L \$L \$L 840 40
done
EOF2
