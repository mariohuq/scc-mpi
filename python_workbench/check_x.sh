#!/usr/bin/env bash
N=1000
N=$1

if [ $HOSTNAME = 'login1.cluster' ]; then
    cluster_python() {
        module load python/3.13
        python3 "$@"
    }
    PYTHON='cluster_python'
else
    PYTHON='.venv/Scripts/python.exe'
fi

$PYTHON python_workbench/check_x.py \
    --expected-x data/x_$N.dat --real-x results/x_${N}_res.dat