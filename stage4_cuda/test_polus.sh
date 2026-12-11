#!/bin/bash

mkdir -p results_test

bsub <<EOF2
#BSUB -J cuda_test
#BSUB -n 4
#BSUB -W 00:10
#BSUB -x
#BSUB -m "polus-c2-ib polus-c3-ib polus-c4-ib"
#BSUB -R "span[ptile=2] affinity[core(1)]"
#BSUB -gpu "num=2"
#BSUB -o results_test/test.%J.out
#BSUB -e results_test/test.%J.err
echo "# GPUs on nodes:"
mpiexec -n 4 bash -c 'echo \$(hostname) CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES \$(nvidia-smi -L | wc -l) GPUs' | sort
nvidia-smi -L
for p in 1 2 4; do
    mpiexec -n \$p ./gpu_run.sh 1 1 1 32
done
mpiexec -n 4 ./gpu_run.sh 1 1 1 128
EOF2
