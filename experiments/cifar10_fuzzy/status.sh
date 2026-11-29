#!/bin/bash
# Runs done, live runners with their last epoch line, GPU use.
cd "$(dirname "$0")"
. ./env.sh
python - <<'PY'
import json, sys
sys.path.insert(0, "code")
import cfz
for j in cfz.jobs():
    p = cfz.RESULTS / f"{j['tag']}.json"
    try:
        r = json.loads(p.read_text()); c = r.get("curve") or []
        s = (f"done: test at best val {r['test_acc_at_best']:.2f} (epoch {r['best_epoch']} of {r['epochs_run']})" if r.get("status") == "done"
             else f"{r.get('status')}: epoch {len(c)}, best val {c[-1]['best_val_acc']:.2f}, test {c[-1]['test_acc']:.2f}" if c else str(r.get("status")))
    except FileNotFoundError:
        s = "not started"
    print(f"{j['tag']:46s} {s}")
print(f"reference {cfz.REF['tag']}: {cfz.REF['test_acc_at_best']}")
PY
if [ -f logs/runners.pid ]; then
  while read -r pid log; do
    if kill -0 "$pid" 2>/dev/null; then echo "running $pid  $(grep ' epoch ' "$log" | tail -1)"; fi
  done < logs/runners.pid
fi
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
