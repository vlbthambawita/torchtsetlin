#!/usr/bin/env bash
# Clause sweep: Tsetlin.jl first, alone on the CPU; then the GPU jobs, alone on the 3090.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
python code/run.py sweep --impl jl > logs/sweep_jl.log 2>&1
python code/run.py sweep --impl proto --device cuda:0 > logs/sweep_proto.log 2>&1
python code/run.py sweep --impl tt --device cuda:0 > logs/sweep_tt.log 2>&1
python code/report.py
