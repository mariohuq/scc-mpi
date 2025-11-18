#!/usr/bin/env bash
#SBATCH -J all-tm5u20
#SBATCH -p tornado
#SBATCH -o ./out/std/mpi-%A-%a.txt
#SBATCH -e ./out/err/mpi-%A-%a.err
#SBATCH -t 08:00:10
#SBATCH --nodes=1
#SBATCH --ntasks=1

make -s run >all.csv