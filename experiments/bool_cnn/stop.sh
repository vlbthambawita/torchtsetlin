#!/bin/bash
# ./stop.sh        every runner (on every machine sharing this folder) exits after its current epoch (creates STOP)
# ./stop.sh --now  also kills the runners started from this machine at once
# Interrupted jobs start again from their first epoch. To continue: rm STOP; ./run.sh <phase>
cd "$(dirname "$0")"
touch STOP
echo "STOP created: runners exit after their current epoch. Remove it (rm STOP) before the next ./run.sh"
if [ "${1:-}" = "--now" ] && [ -f logs/runners.pid ]; then
  while read -r pid log; do kill -TERM -- "-$pid" 2>/dev/null && echo "killed $pid"; done < logs/runners.pid
  rm -f results/runs/*.lock
fi
