#!/bin/bash
# The whole programme from one tmux session on its own GPU. Start it in each of the four sessions:
#
#     ./run_session.sh          # 4 runners on this session's GPU
#     ./run_session.sh 2        # or another number of runners
#
# Every session works through the same list (lock files keep two runners off one run):
#   d1   toy problems and the MNIST sweep (114 short runs)
#        then, once, the choice of the settings:  python code/report.py --choose
#   d1b  MNIST with the chosen settings, 3 seeds per clause function
#   d2   the functions that pass the gate against TsetlinMachine and FuzzyTsetlinMachine
#        (flat MNIST, Fashion-MNIST, CIFAR-10)
# A session waits while runs of the current phase are still in progress in other sessions. It stays in
# the foreground: detach from tmux as usual. Safe to restart: finished runs are skipped. ./stop.sh stops.
# The CIFAR-10 runs of d2 need about 25 GiB each, so they run one per GPU at the end.
set -uo pipefail
cd "$(dirname "$0")"
. ./env.sh
N=${1:-4}
[ -f .cache/data/mnist.npz ] || { echo "run ./setup.sh first"; exit 1; }
if [ -f STOP ]; then echo "STOP file present: remove it (rm STOP) to run again"; exit 1; fi
mkdir -p logs
ME=$(hostname -s)_gpu${CUDA_VISIBLE_DEVICES:-x}_$$

left() {            # runs of phase $1 (with tag filter $2) that have no finished record yet
  python - "$1" "${2:-}" <<'PY'
import json, sys
sys.path.insert(0, "code")
import jobs as J
n = 0
for j in J.jobs(sys.argv[1]):
    if sys.argv[2] in j["tag"]:
        try:
            n += json.loads((J.RESULTS / f"{j['tag']}.json").read_text()).get("status") != "done"
        except (FileNotFoundError, json.JSONDecodeError):
            n += 1
print(n)
PY
}

phase() {           # phase, runners, tag filter
  local ph=$1 n=$2 only=${3:-} tries=0
  while [ "$(left "$ph" "$only")" -gt 0 ] && [ ! -f STOP ]; do
    echo "[$(date +%H:%M:%S)] $ph ${only:+($only) }: $(left "$ph" "$only") runs left, starting $n runner(s)"
    for k in $(seq "$n"); do
      python code/run.py "$ph" --only "$only" --device cuda:0 >> "logs/${ph}_${ME}_$k.log" 2>&1 &
      sleep 3
    done
    wait
    # what is left now is either running in another session (lock files) or failed here
    while [ "$(left "$ph" "$only")" -gt 0 ] && ls results/runs/*.lock >/dev/null 2>&1 && [ ! -f STOP ]; do sleep 30; done
    tries=$((tries + 1))
    if [ "$tries" -ge 3 ] && [ "$(left "$ph" "$only")" -gt 0 ]; then
      echo "$ph: $(left "$ph" "$only") runs still unfinished after 3 rounds; see logs/${ph}_${ME}_*.log (grep FAILED)"; return 1
    fi
  done
}

phase d1 "$N" || exit 1
[ -f STOP ] && exit 0
flock results/.choose.lock -c '[ -f results/choice_d1.json ] || python code/report.py --choose' || exit 1
python code/jobs.py > /dev/null
phase d1b "$N" || exit 1
[ -f STOP ] && exit 0
if [ "$(python code/jobs.py d2 | wc -l)" -eq 0 ]; then
  python code/report.py
  echo "No clause function passed the D1 gate: d2 has no runs. See REPORT.md."; exit 0
fi
phase d2 "$N" mnist || exit 1          # matches mnist and fmnist
phase d2 1 cifar10 || exit 1
python code/report.py
echo "[$(date +%H:%M:%S)] this session is done. REPORT.md is written; W&B project TM_DIFF has the curves."
