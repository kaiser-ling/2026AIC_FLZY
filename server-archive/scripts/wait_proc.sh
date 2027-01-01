#!/bin/bash
# wait_proc.sh <pattern> <max_seconds> -- block until no process matches pattern
PATTERN="$1"
MAX="${2:-540}"
ELAPSED=0
while pgrep -f "$PATTERN" > /dev/null; do
    sleep 10
    ELAPSED=$((ELAPSED + 10))
    if [ "$ELAPSED" -ge "$MAX" ]; then
        echo "STILL_RUNNING after ${MAX}s"
        exit 0
    fi
done
echo "PROC_DONE after ~${ELAPSED}s"
