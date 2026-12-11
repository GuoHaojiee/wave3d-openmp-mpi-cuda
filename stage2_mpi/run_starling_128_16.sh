#!/bin/bash

PART=high
P=3.14159265358979323846
mkdir -p results_starling_128_16

prev=""
for cfg in 2:0 2:1 1:0; do
    nodes=${cfg%:*}
    reorder=${cfg#*:}
    ppn=$((16/nodes))
    for rep in 1 2 3 4 5; do
        dep=""
        if [ -n "$prev" ]; then dep="#SBATCH --dependency=afterany:$prev"; fi

        prev=$(sbatch --parsable <<EOF2 | cut -d';' -f1
#!/bin/bash
#SBATCH --job-name=mpi16_n${nodes}_r${reorder}_$rep
$dep
#SBATCH --partition=$PART
#SBATCH --nodes=$nodes
#SBATCH --ntasks-per-node=$ppn
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --output=results_starling_128_16/n${nodes}_r${reorder}_$rep.%j.out
#SBATCH --error=results_starling_128_16/n${nodes}_r${reorder}_$rep.%j.err
echo "# nodes=$nodes reorder=$reorder rep=$rep"
srun --ntasks-per-node=$ppn --cpus-per-task=1 --cpu-bind=cores hostname | sort | uniq -c
for L in 1 $P; do
    srun --ntasks-per-node=$ppn --cpus-per-task=1 --cpu-bind=cores ./wave_mpi \$L \$L \$L 128 $reorder
done
EOF2
)
        echo "n${nodes}_r${reorder}_$rep: job $prev"
    done
done
