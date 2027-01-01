#!/bin/bash
# wait_done.sh <logfile> <max_seconds> -- block until log contains DONE or deadline
LOG="$1"
MAX="${2:-540}"
ELAPSED=0
while true; do
    if grep -q '^DONE ' "$LOG" 2>/dev/null; then
        echo "LOG_DONE after ~${ELAPSED}s"
        exit 0
    fi
    if ! pgrep -f run_local_qwen35.py > /dev/null; then
        echo "PROC_GONE after ~${ELAPSED}s (no DONE marker)"
        exit 0
    fi
    sleep 15
    ELAPSED=$((ELAPSED + 15))
    if [ "$ELAPSED" -ge "$MAX" ]; then
        echo "STILL_RUNNING after ${MAX}s"
        exit 0
    fi
done
