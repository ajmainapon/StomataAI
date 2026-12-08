#!/usr/bin/env bash
# Full rerun on rmedu-07 (RTX 3090 Ti) with the revised Roboflow exports of 8 Dec 2026
# (control v10, stress v2-last-dance). Same commands and hyper-parameters as
# Mask R-CNN uses --workers 6 (12 workers exhausted the 30 GB RAM of rmedu-07: OOM kill 8 Dec 12:02).
# run_queue_v2.sh; order changed so the experiments reported in the paper finish first:
#   B  (YOLO x 3 seeds) -> A0 (Mask R-CNN 800/1333 x 3 seeds) -> D -> paper analysis
#   -> A (Mask R-CNN 480/640 x 3) -> C (1280 sweep) -> D -> analysis again
set -u
REPO=/home/rmedu-07/stomataAI/repo
cd /home/rmedu-07/stomataAI
source ~/anaconda3/etc/profile.d/conda.sh
conda activate stomataai
export STOMATA_RAW=/home/rmedu-07/stomataAI/v2/data/raw
DATA=/home/rmedu-07/stomataAI/v2/data/yolo/data.yaml
RUNS=/home/rmedu-07/stomataAI/v2/runs
LOGS=v2/logs
mkdir -p "$LOGS" "$RUNS"
stamp () { date "+%Y-%m-%d %H:%M:%S"; }
note  () { echo "[$(stamp)] $*" | tee -a "$LOGS/queue.log"; }
note "v3 queue started on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$LOGS/queue.log"
python -c "import torch,torchvision,ultralytics;print('torch',torch.__version__,'tv',torchvision.__version__,'ultralytics',ultralytics.__version__)" | tee -a "$LOGS/queue.log"

phase_B () {
for SEED in 42 43 44; do
  for M in yolov8s-seg yolo26s-seg; do
    TAG="${M//-seg/}_640_s${SEED}"
    if [ -f "$RUNS/$TAG/weights/best.pt" ] && [ -f "$RUNS/$TAG/results.csv" ] && grep -q . "$RUNS/$TAG/weights/best.pt"; then note "skip $TAG (done)"; continue; fi
    note "Phase B: $M imgsz 640, seed $SEED"
    yolo segment train model="${M}.pt" data="$DATA" \
        epochs=100 patience=30 imgsz=640 batch=8 seed="$SEED" \
        optimizer=auto lr0=0.01 weight_decay=0.0005 amp=True workers=12 \
        project="$RUNS" name="$TAG" exist_ok=True plots=True \
        > "$LOGS/${TAG}.log" 2>&1 && note "  ok" || note "  FAILED -> $TAG"
  done
done; }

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

analysis () {
  note "Analysis ($1)"
  for S in "src/analysis/tables_v2_seeds.py --device 0" figures/v2/make_fig4_5_6_8.py figures/v2/make_fig7.py \
           figures/v2/make_fig10.py figures/v2/export_fig10_counts.py; do
    N=$(basename ${S%% *} .py)
    python "$REPO/$S" > "$LOGS/analysis_${1}_${N}.log" 2>&1 && note "  ok $N" || note "  FAILED $N"
  done; }

phase_B
for SEED in 42 43 44; do mrcnn maskrcnn_orig800_s${SEED} $SEED 800 1333 2 --no-augment; done
phase_D
analysis paper
for SEED in 42 43 44; do mrcnn maskrcnn_m640_s${SEED} $SEED 480 640 2; done
for M in yolov8s-seg yolo26s-seg; do
  TAG="${M//-seg/}_1280_s42"
  if [ -f "$RUNS/$TAG/weights/best.pt" ]; then note "skip $TAG (done)"; continue; fi
  note "Phase C: $M imgsz 1280, seed 42"
  yolo segment train model="${M}.pt" data="$DATA" epochs=100 patience=30 imgsz=1280 batch=2 seed=42 \
      optimizer=auto lr0=0.01 weight_decay=0.0005 amp=True workers=12 \
      project="$RUNS" name="$TAG" exist_ok=True plots=True > "$LOGS/${TAG}.log" 2>&1 && note "  ok" || note "  FAILED -> $TAG"
done
mrcnn maskrcnn_m1280_s42 42 960 1280 1
phase_D
analysis all
note "v3 queue finished"
