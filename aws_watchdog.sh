#!/usr/bin/env bash
set -u

BASE=/home/ec2-user/SiteMamba
ENV=/home/ec2-user/sitemamba-env311/bin/activate
LOG="$BASE/watchdog.log"
MAX_RESTARTS=3
restarts=0

echo "[$(date -Is)] watchdog started" >> "$LOG"
while true; do
    if [ -f "$BASE/outputs/loso_results_complete.csv" ]; then
        echo "[$(date -Is)] complete results found; watchdog exiting" >> "$LOG"
        exit 0
    fi

    if pgrep -f 'jupyter-nbconvert.*research.ipynb' >/dev/null 2>&1; then
        echo "[$(date -Is)] training process active" >> "$LOG"
    elif [ "$restarts" -lt "$MAX_RESTARTS" ]; then
        restarts=$((restarts + 1))
        tmux kill-session -t sitemamba 2>/dev/null || true
        tmux new-session -d -s sitemamba "cd '$BASE' && source '$ENV' && export SITEMAMBA_RUN_MODE=publication && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 research.ipynb >> resume_run.log 2>&1"
        echo "[$(date -Is)] training was not active; restarted attempt $restarts/$MAX_RESTARTS" >> "$LOG"
    else
        echo "[$(date -Is)] restart limit reached; manual inspection required" >> "$LOG"
        exit 1
    fi
    sleep 1800
done
