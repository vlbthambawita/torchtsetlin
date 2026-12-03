#!/bin/bash
# Records per phase, the last epoch line of every live runner, GPU use.
cd "$(dirname "$0")"
. ./env.sh
python - <<'PY'
import json, sys
sys.argv = ["x"]
import long as L
for ph, only in (("m", "_mnist_"), ("m", "_fmnist_"), ("c", "")):
    js = [j for j in L.jobs(ph) if only in j["tag"]]
    done = sum(1 for j in js if (L.RES / "runs" / f"{j['tag']}.json").exists())
    live = sum(1 for j in js if (L.RES / "runs" / f"{j['tag']}.lock").exists())
    print(f"{ph}{' ' + only.strip('_') if only else ''}: {done} of {len(js)} done, {live} running")
PY
for log in $(ls -t logs/[mc]_*.log 2>/dev/null | head -8); do
  line=$(grep ' epoch ' "$log" | tail -1 | cut -c1-140)
  [ -n "$line" ] && echo "$(basename "$log"): $line"
done
tmux ls 2>/dev/null | grep '^nnu' || true
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
