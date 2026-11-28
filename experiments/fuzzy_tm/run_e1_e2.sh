#!/usr/bin/env bash
# E1 alone on the machine (it is a timing run), then E2: Tsetlin.jl on the CPU, the prototype on both GPUs.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
python code/run.py e1 > logs/e1.log 2>&1
python code/run.py e2 --impl jl > logs/e2_jl.log 2>&1 &
python code/run.py e2 --impl proto --device cuda:0 > logs/e2_gpu0.log 2>&1 &
sleep 5
python code/run.py e2 --impl proto --device cuda:1 > logs/e2_gpu1.log 2>&1 &
wait
python code/report.py
