#!/bin/bash
# ./stop.sh        every runner exits after its current epoch (creates STOP); a stopped run starts again
#                  from its first epoch next time (runs take minutes)
# ./stop.sh --now  also kills the runners started from this machine at once
# To continue: rm STOP; ./run.sh <phase>
cd "$(dirname "$0")"
touch STOP
echo "STOP created. Remove it (rm STOP) before the next ./run.sh"
if [ "${1:-}" = "--now" ] && [ -f logs/runners.pid ]; then
  while read -r pid log; do kill -TERM -- "-$pid" 2>/dev/null && echo "killed $pid"; done < logs/runners.pid
  rm -f results/runs/*.lock
fi
