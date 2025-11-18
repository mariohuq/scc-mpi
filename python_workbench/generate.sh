#!/usr/bin/env bash
N=10000000 # 728. TiB
N=20000
N=10000
N=5000
N=4000
N=2000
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

$PYTHON python_workbench/generate.py --output-ab "data/ab_${N}.dat"\
    --output-x "data/x_${N}.dat"\
    --dimension $N
