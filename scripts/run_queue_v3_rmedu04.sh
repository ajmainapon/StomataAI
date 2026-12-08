#!/usr/bin/env bash
# Second GPU (rmedu-04, RTX 3090 Ti) for the 8 Dec 2026 rerun, to finish sooner.
# Same data, code, versions and hyper-parameters as run_queue_v3_rmedu07.sh.
#   1. Mask R-CNN 800/1333, no augmentation, seed 44 (paper) + Phase D selection
#      -> its run folder (selection/, final.pt) is copied to rmedu-07 for the paper analysis
#   2. Phase A: Mask R-CNN 480/640 augmented, seeds 42-44 + Phase D selection
# Mask R-CNN uses --workers 6 (12 workers exhausted the 30 GB RAM on rmedu-07).
set -u
ROOT=/home/rmedu-04/stomataAI
REPO=$ROOT/repo
cd "$ROOT"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate stomataai
export STOMATA_RAW=$ROOT/v2/data/raw
RUNS=$ROOT/v2/runs
LOGS=v2/logs
mkdir -p "$LOGS" "$RUNS"
stamp () { date "+%Y-%m-%d %H:%M:%S"; }
note  () { echo "[$(stamp)] $*" | tee -a "$LOGS/queue.log"; }
note "v3 queue (rmedu-04) started on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$LOGS/queue.log"
python -c "import torch,torchvision,ultralytics;print('torch',torch.__version__,'tv',torchvision.__version__,'ultralytics',ultralytics.__version__)" | tee -a "$LOGS/queue.log"

[ -f v2/data/yolo/data.yaml ] || { note "building dataset"; python "$REPO/src/data/build_v2_dataset.py" > "$LOGS/build.log" 2>&1 && note "  ok" || note "  FAILED build"; }

mrcnn () { # $1 tag, $2 seed, $3 min, $4 max, $5 batch, rest extra args
  local OUT=$RUNS/$1; shift
  if [ -f "$OUT/final.pt" ]; then note "skip $(basename $OUT) (done)"; return; fi
  note "Mask R-CNN $(basename $OUT)"
  python "$REPO/src/train_maskrcnn_matched.py" --seed "$1" --min-size "$2" --max-size "$3" \
      --epochs 30 --batch "$4" --workers 6 --out "$OUT" "${@:5}" \
      > "$LOGS/$(basename $OUT).log" 2>&1 && note "  ok" || note "  FAILED"; }

phase_D () {
for RUN in "$RUNS"/maskrcnn_*; do
  [ -f "$RUN/final.pt" ] || continue
  case "$RUN" in *m1280*) MIN=960; MAX=1280 ;; *orig800*) MIN=800; MAX=1333 ;; *) MIN=480; MAX=640 ;; esac
  for SPLIT in valid test; do
    [ -f "$RUN/selection/selection_${SPLIT}.json" ] && continue
    note "Phase D: select/evaluate $(basename "$RUN") on $SPLIT"
    python "$REPO/src/select_maskrcnn_checkpoint.py" --ckpt-dir "$RUN" --split "$SPLIT" --out "$RUN/selection" \
        --min-size "$MIN" --max-size "$MAX" > "$LOGS/select_$(basename "$RUN")_${SPLIT}.log" 2>&1 \
      && note "  ok" || note "  FAILED"
  done
done; }

mrcnn maskrcnn_orig800_s44 44 800 1333 2 --no-augment
phase_D
note "HANDOFF READY maskrcnn_orig800_s44"
for SEED in 42 43 44; do mrcnn maskrcnn_m640_s${SEED} $SEED 480 640 2; done
phase_D
note "v3 queue (rmedu-04) finished"
