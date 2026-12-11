#!/bin/bash

PART=high
P=3.14159265358979323846
mkdir -p results_starling

prev=""
for pt in 1:1 1:4 2:4 4:4 8:4 4:2 8:2; do
    p=${pt%:*}
    t=${pt#*:}
    nodes=2
    ppn=$((p/2))
    if [ $p -eq 1 ]; then nodes=1; ppn=1; fi
    dep=""
    if [ -n "$prev" ]; then dep="#SBATCH --dependency=afterany:$prev"; fi

    prev=$(sbatch --parsable <<EOF2 | cut -d';' -f1
#!/bin/bash
#SBATCH --job-name=hyb_${p}x${t}
$dep
#SBATCH --partition=$PART
#SBATCH --nodes=$nodes
#SBATCH --ntasks-per-node=$ppn
#SBATCH --cpus-per-task=$t
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --output=results_starling/hyb_${p}x${t}.%j.out
#SBATCH --error=results_starling/hyb_${p}x${t}.%j.err
export OMP_NUM_THREADS=$t
export OMP_PLACES=cores
export OMP_PROC_BIND=close
echo "# MPI processes per node and binding:"
srun --ntasks-per-node=$ppn --cpus-per-task=$t --cpu-bind=cores bash -c 'echo \$(hostname) \$(grep Cpus_allowed_list /proc/self/status)' | sort
for L in 1 $P; do
    for N in 128 256 512; do
        srun --ntasks-per-node=$ppn --cpus-per-task=$t --cpu-bind=cores ./wave_hybrid \$L \$L \$L \$N
    done
done
EOF2
)
    echo "hyb_${p}x${t}: job $prev"
done
