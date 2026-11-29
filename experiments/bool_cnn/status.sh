#!/bin/bash
# Records per phase, live runners and their last line, GPU use.
cd "$(dirname "$0")"
. ./env.sh
python - <<'PY'
import sys; sys.path.insert(0, "code")
from pathlib import Path
from jobs import jobs
for ph in ("main", "wide"):
    js = jobs(ph); done = sum(Path(f"results/runs/{j['name']}.json").exists() for j in js)
    print(f"{ph}: {done} of {len(js)} records, {len(list(Path('results/runs').glob('*.lock')))} jobs claimed now" if ph == "main" else f"{ph}: {done} of {len(js)} records")
PY
if [ -f logs/runners.pid ]; then
  while read -r pid log; do
    if kill -0 "$pid" 2>/dev/null; then echo "running $pid  $(grep '^\[' "$log" | tail -1)  $(tail -n 1 "$log")"; fi
  done < logs/runners.pid
fi
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
