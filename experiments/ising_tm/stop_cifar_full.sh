#!/bin/bash
# Stop every runner of this programme after its current epoch (a checkpoint is written). Then: rm STOP
cd "$(dirname "$0")"
touch STOP
echo "STOP created; remove it (rm STOP) before the next start"
