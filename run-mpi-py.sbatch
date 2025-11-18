#!/usr/bin/env bash
#SBATCH -J mpi-py-tm5u20
#SBATCH -p tornado
#SBATCH -o ./out/std/mpi-py-%A-%a.txt
#SBATCH -e ./out/err/mpi-py-%A-%a.err
#SBATCH -t 00:1:30
set -e

###SBATCH --mail-user=kondraev.de@edu.spbstu.ru
###SBATCH --mail-type=ALL

if [[ -f /etc/profile.d/modules-basis.sh ]]; then
  source /etc/profile.d/modules-basis.sh
fi

module purge
module load mpi/openmpi/4.1.6/gcc/11

N=20000
N_IT=56 # < 2^31

printf "%d\t" ${SLURM_NNODES}
mpiexec --np $SLURM_ARRAY_TASK_ID --mca orte_base_help_aggregate 0 .venv/bin/python3 conj_grad_mpi.py --input data/ab_$N.dat --output results/x_${N}_res.dat \
    --n-iterations ${N_IT}