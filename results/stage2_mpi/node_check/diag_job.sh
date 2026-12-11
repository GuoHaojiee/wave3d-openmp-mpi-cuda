#!/bin/bash
hostname
mpiexec bash -c 'grep Cpus_allowed_list /proc/self/status'
mpiexec ./wave_mpi 1 1 1 256
