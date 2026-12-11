#!/bin/bash

PART=high
mkdir -p results_check

sbatch <<EOF2
#!/bin/bash
#SBATCH --job-name=check
#SBATCH --partition=$PART
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --output=results_check/check.%j.out
#SBATCH --error=results_check/check.%j.err
echo "# MPI: 4 processes, 2 per node, 1 core each"
srun --ntasks-per-node=2 --cpus-per-task=1 --cpu-bind=cores bash -c 'echo \$(hostname) \$(grep Cpus_allowed_list /proc/self/status)' | sort
echo "# MPI + OpenMP: 4 processes, 2 per node, 4 cores each"
srun --ntasks-per-node=2 --cpus-per-task=4 --cpu-bind=cores bash -c 'echo \$(hostname) \$(grep Cpus_allowed_list /proc/self/status)' | sort
echo "# wave_mpi, 4 processes"
srun --ntasks-per-node=2 --cpus-per-task=1 --cpu-bind=cores ./wave_mpi 1 1 1 128
EOF2
