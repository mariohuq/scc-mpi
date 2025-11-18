#!/usr/bin/env bash
set -e

make mpi
mkdir -p out/std
mkdir -p out/err

printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "NNODES" "target" "n_threads" "n" "n_iterations" "residual" "elapsed_time" >out/std/mpi-0000.txt
sbatch --array=39-56 --nodes=1 run-mpi.sbatch
# sbatch --array=57-112 --nodes=2 run-mpi.sbatch

cpu per task
nnodes

2 57 