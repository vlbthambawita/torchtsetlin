# Sourced by run_session.sh and run_conv.sh (after ME is set): left <phase> [tag filter], phase <phase> <runners> [tag filter].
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
