#!/usr/bin/env bash
# E4 (ablation) and E5 (batch against sequential) on MNIST and Fashion-MNIST (user, 2026-11-28).
# The sequential prototype is bound by launches, not by the GPU, so several runners share each GPU;
# jobs are claimed with lock files. Epoch times of these records are therefore not timings.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PER_GPU=${PER_GPU:-4}
for gpu in 0 1; do
  for k in $(seq "$PER_GPU"); do
    ( python code/run.py e4 --impl proto --only mnist --device cuda:$gpu
      python code/run.py e5 --impl proto --only mnist --device cuda:$gpu ) > logs/e4_e5_gpu${gpu}_$k.log 2>&1 &
    sleep 5
  done
done
wait
python code/report.py
