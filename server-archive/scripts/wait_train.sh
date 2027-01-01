#!/bin/bash
# wait_train.sh <fold_log> <pattern> <max_seconds>
LOG="$1"
PATTERN="$2"
MAX="${3:-540}"
ELAPSED=0
while true; do
    if grep -q 'done steps=' "$LOG" 2>/dev/null; then
        echo "LOG_DONE after ~${ELAPSED}s"
        exit 0
    fi
    if ! pgrep -f "$PATTERN" > /dev/null; then
        echo "PROC_GONE after ~${ELAPSED}s (no done marker)"
        exit 0
    fi
    sleep 15
    ELAPSED=$((ELAPSED + 15))
    if [ "$ELAPSED" -ge "$MAX" ]; then
        echo "STILL_RUNNING after ${MAX}s"
        exit 0
    fi
done
