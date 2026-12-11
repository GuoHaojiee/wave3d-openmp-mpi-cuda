#!/bin/bash

PART=high
P=3.14159265358979323846
mkdir -p results_starling

prev=""
for p in 1 4 8 16 32; do
    nodes=2
    ppn=$((p/2))
    if [ $p -eq 1 ]; then nodes=1; ppn=1; fi
    dep=""
    if [ -n "$prev" ]; then dep="#SBATCH --dependency=afterany:$prev"; fi

    prev=$(sbatch --parsable <<EOF2 | cut -d';' -f1
#!/bin/bash
#SBATCH --job-name=mpi_$p
$dep
#SBATCH --partition=$PART
#SBATCH --nodes=$nodes
#SBATCH --ntasks-per-node=$ppn
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --output=results_starling/mpi_$p.%j.out
#SBATCH --error=results_starling/mpi_$p.%j.err
echo "# MPI processes per node and binding:"
srun --ntasks-per-node=$ppn --cpus-per-task=1 --cpu-bind=cores bash -c 'echo \$(hostname) \$(grep Cpus_allowed_list /proc/self/status)' | sort
for L in 1 $P; do
    for N in 128 256 512; do
        srun --ntasks-per-node=$ppn --cpus-per-task=1 --cpu-bind=cores ./wave_mpi \$L \$L \$L \$N
    done
done
EOF2
)
    echo "mpi_$p: job $prev"
done
