#!/bin/bash
# Records per phase, live runners with their last epoch line, GPU use.
cd "$(dirname "$0")"
. ./env.sh
python - <<'PY'
import json, sys
sys.path.insert(0, "code")
import jobs as J
for ph in ("price", "e1", "e2", "c1", "c2"):
    js = J.jobs(ph); st = {"done": 0, "running": 0, "oom": 0}
    for j in js:
        try:
            s = json.loads((J.RESULTS / f"{j['tag']}.json").read_text()).get("status")
            st[s] = st.get(s, 0) + 1
        except FileNotFoundError:
            pass
    print(f"{ph}: {st['done']} of {len(js)} done, {st['running']} started and not finished, {st['oom']} out of memory")
print("fuzzy setting of e2 and c1:", J.choice())
print("arm of c2:", J.choice_cifar())
PY
if [ -f logs/runners.pid ]; then
  while read -r pid log; do
    if kill -0 "$pid" 2>/dev/null; then echo "running $pid  $(grep -E ' epoch |ms per update' "$log" | tail -1)"; fi
  done < logs/runners.pid
fi
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
