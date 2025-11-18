#!/usr/bin/env bash
#SBATCH -J mpi-tm5u20
#SBATCH -p tornado
#SBATCH -o ./out/std/mpi-%A-%a.txt
#SBATCH -e ./out/err/mpi-%A-%a.err
#SBATCH -t 00:5:45
set -e

###SBATCH --mail-user=kondraev.de@edu.spbstu.ru
###SBATCH --mail-type=ALL

if [[ -f /etc/profile.d/modules-basis.sh ]]; then
  source /etc/profile.d/modules-basis.sh
fi

module purge
module load mpi/openmpi/4.1.6/gcc/11

N=20000
N_IT=2000000000 # < 2^31

# NNODES=`[ $SLURM_ARRAY_TASK_ID -gt 56 ] && echo 2 || echo 1`

printf "%d\t" ${SLURM_NNODES}
mpiexec --np $SLURM_ARRAY_TASK_ID  --mca orte_base_help_aggregate 0 ./mpi -i data/ab_$N.dat -o results/x_${N}_res.dat \
    --n-iterations ${N_IT}