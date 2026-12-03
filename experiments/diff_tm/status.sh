#!/bin/bash
# Records per phase, live runners with their last epoch line, GPU use.
cd "$(dirname "$0")"
. ./env.sh
python - <<'PY'
import json, sys
sys.path.insert(0, "code")
import jobs as J
for ph in ("d1", "d1b", "d2", "ab", "sc", "cv", "cv2"):
    js = J.jobs(ph)
    done = sum(1 for j in js if (J.RESULTS / f"{j['tag']}.json").exists())
    print(f"{ph}: {done} of {len(js)} done")
print("settings of d1b:", None if J.choice() is None else J.choice()["settings"])
print("functions that passed the gate (d2):", [c["clause"] + (str(c["LF"]) if c["clause"] == "linear" else "") for c in J.passed()])
PY
if [ -f logs/runners.pid ]; then
  while read -r pid log; do
    if kill -0 "$pid" 2>/dev/null; then echo "running $pid  $(grep ' epoch ' "$log" | tail -1 | cut -c1-150)"; fi
  done < logs/runners.pid
fi
for pid in $(pgrep -f "code/run.py (d1|d1b|d2|ab|sc|cv|cv2)" 2>/dev/null); do echo "runner $pid: $(tr '\0' ' ' < /proc/$pid/cmdline | cut -c1-80)"; done
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
