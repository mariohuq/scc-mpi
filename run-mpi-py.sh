#!/usr/bin/env bash
set -e

make mpi
mkdir -p out/std
mkdir -p out/err

N_NODES_S='1 2 3 4 5'
N_TASKS_PER_NODE_S='1 2 4 8 16 32 56'
NT_S=`seq -s ' ' 25 25`
# N_NODES_S=2
# N_TASKS_PER_NODE_S=2

printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" NNODES "target" "n_threads" "n" "n_iterations" "residual" "elapsed_time" >out/std/mpi-0000.txt

sbatch  --array=1-56 run-mpi-py.sbatch
