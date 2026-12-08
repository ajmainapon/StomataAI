#!/usr/bin/env bash
# rmedu-07 follow-up queue after the work was split with rmedu-04 (8 Dec 2026).
# Started by handoff_guard_rmedu07.sh when the first queue reached Mask R-CNN seed 44,
# which rmedu-04 trains instead. Order:
#   Phase D (seeds 42, 43) -> wait for seed 44 from rmedu-04 -> paper analysis
#   -> Phase C (YOLO 1280 x2, Mask R-CNN 960/1280) -> Phase D -> analysis again
set -u
ROOT=/home/rmedu-07/stomataAI
REPO=$ROOT/repo
cd "$ROOT"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate stomataai
export STOMATA_RAW=$ROOT/v2/data/raw
DATA=$ROOT/v2/data/yolo/data.yaml
RUNS=$ROOT/v2/runs
LOGS=v2/logs
stamp () { date "+%Y-%m-%d %H:%M:%S"; }
note  () { echo "[$(stamp)] $*" | tee -a "$LOGS/queue.log"; }
note "v3b queue started (seed 44 and Phase A run on rmedu-04)"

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
    python $REPO/$S > "$LOGS/analysis_${1}_${N}.log" 2>&1 && note "  ok $N" || note "  FAILED $N"
  done; }

phase_D
S44=$RUNS/maskrcnn_orig800_s44/selection
note "waiting for seed 44 from rmedu-04 ($S44)"
until [ -f "$S44/selection_valid.json" ] && [ -f "$S44/selection_test.json" ] && [ -f "$RUNS/maskrcnn_orig800_s44/COPY_DONE" ]; do sleep 30; done
note "seed 44 received"
if [ -f v2/tables/v2_tables_seeds.json ] && [ v2/tables/v2_tables_seeds.json -nt "$RUNS/maskrcnn_orig800_s44/COPY_DONE" ]; then
  note "skip paper analysis (done)"
else
  analysis paper
fi

for M in yolov8s-seg yolo26s-seg; do
  TAG="${M//-seg/}_1280_s42"
  if [ -f "$RUNS/$TAG/weights/best.pt" ]; then note "skip $TAG (done)"; continue; fi
  note "Phase C: $M imgsz 1280, seed 42"
  yolo segment train model="${M}.pt" data="$DATA" epochs=100 patience=30 imgsz=1280 batch=2 seed=42 \
      optimizer=auto lr0=0.01 weight_decay=0.0005 amp=True workers=12 \
      project="$RUNS" name="$TAG" exist_ok=True plots=True > "$LOGS/${TAG}.log" 2>&1 && note "  ok" || note "  FAILED -> $TAG"
done
OUT=$RUNS/maskrcnn_m1280_s42
if [ ! -f "$OUT/final.pt" ]; then
  note "Mask R-CNN maskrcnn_m1280_s42"
  python "$REPO/src/train_maskrcnn_matched.py" --seed 42 --min-size 960 --max-size 1280 \
      --epochs 30 --batch 1 --workers 6 --out "$OUT" > "$LOGS/maskrcnn_m1280_s42.log" 2>&1 && note "  ok" || note "  FAILED"
fi
phase_D
note "v3b queue finished"
