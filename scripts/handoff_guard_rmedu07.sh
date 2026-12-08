#!/usr/bin/env bash
# Runs on rmedu-07 beside the first queue (tmux session stomata_queue). When that queue
# starts Mask R-CNN seed 44 (trained on rmedu-04 instead), stop it, remove the partial
# seed-44 folder and start run_queue_rmedu07_part2.sh in tmux session stomata_part2.
ROOT=/home/rmedu-07/stomataAI
L=$ROOT/v2/logs/queue.log
until grep -q "Mask R-CNN maskrcnn_orig800_s44" "$L"; do sleep 5; done
tmux kill-session -t stomata_queue 2>/dev/null
sleep 5
for p in $(pgrep -f "maskrcnn_orig800_s44"); do [ "$p" != "$$" ] && kill "$p" 2>/dev/null; done
sleep 5
rm -rf "$ROOT/v2/runs/maskrcnn_orig800_s44"
echo "[$(date "+%Y-%m-%d %H:%M:%S")] handoff: stopped first queue at seed 44 (trained on rmedu-04)" >> "$L"
tmux new-session -d -s stomata_part2 "bash $ROOT/repo/scripts/run_queue_rmedu07_part2.sh; exec bash"
