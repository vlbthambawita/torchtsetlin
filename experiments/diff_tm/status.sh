#!/bin/bash
# Records per phase, live runners with their last epoch line, GPU use.
cd "$(dirname "$0")"
. ./env.sh
python - <<'PY'
import json, sys
sys.path.insert(0, "code")
import jobs as J
for ph in ("d1", "d1b"):
    js = J.jobs(ph)
    done = sum(1 for j in js if (J.RESULTS / f"{j['tag']}.json").exists())
    print(f"{ph}: {done} of {len(js)} done")
print("settings of d1b:", None if J.choice() is None else J.choice()["settings"])
PY
if [ -f logs/runners.pid ]; then
  while read -r pid log; do
    if kill -0 "$pid" 2>/dev/null; then echo "running $pid  $(grep ' epoch ' "$log" | tail -1 | cut -c1-150)"; fi
  done < logs/runners.pid
fi
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
