# StomataAI

Code for **"Stomatal Phenotyping in Chickpea (*Cicer arietinum* L.) under
Drought Stress Using Deep-Learning Instance-Segmentation Models"** (manuscript
under review).

Three instance-segmentation architectures — YOLOv8s-seg, YOLO26s-seg and
Mask R-CNN (ResNet-50 FPN) — are trained three times each on identical
image-level splits and evaluated on a common held-out test set, with average
precision reported separately for guard-cell complexes and stomatal pores.

## Dataset

Nail-polish impressions of the abaxial epidermis of chickpea variety
BARI Chola-5, imaged at 400×. Plants were grown under a well-watered control
or with water withheld for 15 days (drought stress). Roboflow exported the
control images at 2048 × 1536 px and the drought images at 2560 × 1920 px.

| Treatment | Split | Images | Guard-cell | Pore | Background-only |
|---|---|---:|---:|---:|---:|
| Control | train / valid / test | 223 / 48 / 47 | 2,740 / 511 / 602 | 858 / 244 / 205 | 3 / 8 / 0 |
| Drought | train / valid / test | 136 / 29 / 29 | 1,265 / 254 / 275 | 342 / 68 / 77 | 0 / 0 / 0 |
| **Total** | **359 / 77 / 76** | **512** | **5,647** | **1,794** | **11** |

600 images were acquired; 512 are present in the annotated Roboflow export
(COCO instance segmentation). The export also declares a `stomata` category
with zero annotations, which is excluded from macro AP.

**Imagery, annotations and trained weights are not redistributed here.** They
are excluded by `.gitignore`; individual Mask R-CNN checkpoints also exceed
GitHub's 100 MB per-file limit.

## Results reported in the manuscript

All results come from the rerun of 8 December 2026 on the revised annotations
(`results/v3/`). Earlier results (v1, v2) were removed from the working tree
and remain only in the git history; **none of their numbers appear in the
manuscript.**

Pooled held-out test set (76 images, 1,159 instances), mean ± SD over seeds
42, 43 and 44. Source: [`results/v3/tables/v2_tables_seeds.json`](results/v3/tables/v2_tables_seeds.json).

| Model | Box mAP@0.50 | Box mAP@0.50:0.95 | Mask mAP@0.50 | Mask mAP@0.50:0.95 |
|---|---|---|---|---|
| YOLOv8s-seg | 0.653 ± 0.016 | 0.473 ± 0.013 | 0.596 ± 0.008 | 0.383 ± 0.002 |
| YOLO26s-seg | **0.654 ± 0.006** | **0.481 ± 0.007** | **0.598 ± 0.007** | 0.386 ± 0.005 |
| Mask R-CNN | 0.613 ± 0.040 | 0.436 ± 0.012 | 0.576 ± 0.022 | **0.437 ± 0.008** |

Class-specific mask AP@0.50:0.95 ranges from 0.69 to 0.82 for guard-cell
complexes and from 0.04 to 0.16 for pores across models and treatments:
pore segmentation, not the choice of architecture, is the limiting factor.
The JSON holds every per-seed, per-treatment value behind Tables 3 and 4 and
Fig. 4 of the manuscript.

**Input-size comparison** (manuscript Table 5; details in
[`results/v3/EXTRA_RUNS.md`](results/v3/EXTRA_RUNS.md)). Mask R-CNN at
480/640 px (seeds 42-44, flip and colour augmentation) reaches mask
mAP@0.50:0.95 0.406 ± 0.003 but finds no pores; at 1280 px (seed 42 only)
YOLOv8s-seg, YOLO26s-seg and Mask R-CNN reach 0.438, 0.441 and 0.459.

## Layout

```
configs/
  data_v2.yaml                     YOLO dataset config
  data.yaml                        YOLO dataset config (v1, superseded)
src/
  data/build_v2_dataset.py         builds COCO + YOLO views from the Roboflow export
  data/check_export.py             sanity-checks a new export against the previous one
  data/check_pores.py              annotation density on added vs existing images
  train_maskrcnn_matched.py        Mask R-CNN training (resolution/augmentation flags,
                                   per-epoch checkpoints, configurable seed)
  select_maskrcnn_checkpoint.py    selects each Mask R-CNN run on validation mask AP
  analysis/tables_v2_seeds.py      per-treatment AP, mean ± SD over seeds
  train_maskrcnn_original.py       v1 Mask R-CNN training (superseded)
  eval_maskrcnn.py                 v1 COCOeval on the test set (superseded)
  evaluate_by_treatment.py         v1 control / drought subset metrics (superseded)
  collect_yolo_seeds.py            v1 seed-variance summary (superseded)
scripts/
  run_queue_v3_rmedu07.sh          full rerun queue; on machine 1 it ran the YOLO seeds and
                                   Mask R-CNN s42-43, then handoff_guard stopped it
  run_queue_v3_rmedu04.sh          rerun queue, second GPU (Mask R-CNN s44, 480/640 px runs)
  run_queue_v3b_rmedu07.sh         analysis, 1280 px runs and their checkpoint selection
  handoff_guard_rmedu07.sh         hands Mask R-CNN seed 44 over from the first GPU to the second
  eval_phaseC_yolo_test.py         test-set scores of the 640 and 1280 px YOLO seed-42 runs
  run_queue_v2.sh, run_queue_v1.sh earlier queues (superseded)
figures/
  v2/make_fig4_5_6_8.py            training curves, confusion matrices, PR/F1, AP by treatment
  v2/make_fig7.py                  qualitative comparison montage
  v2/export_fig10_counts.py        per-image and per-plant counts (CSV)
  v2/make_fig10.py                 manual vs AI counts (per image) and density (per plant)
  v2/export_pr_f1_csv.py           PR/F1 curves and confusion matrices (seed 42) as CSV/JSON
  Figure1_architecture.tex         workflow figure (TikZ)
  Figure7_qualitative.tex, make_figure7_panels.py   v1 qualitative montage (superseded)
results/
  v3/tables/                       pooled and per-treatment AP for all seeds; 1280 px YOLO scores
  v3/runs/                         per-run records: YOLO results.csv and args.yaml;
                                   Mask R-CNN config, training log and checkpoint selection
  v3/figures/                      figure source data (counts, PR/F1, confusion) and figures
  v3/EXTRA_RUNS.md                 input-size comparison
```

## Environment

```bash
conda create -n stomataai python=3.12 -y
conda activate stomataai
pip install -r requirements.txt
```

Reported runs used torch 2.11.0+cu130, torchvision 0.26.0+cu130 and
ultralytics 8.4.104 on two machines with one RTX 3090 Ti (24 GB) each.

## Reproducing the manuscript results

1. Build the dataset views from the Roboflow export:

   ```bash
   python src/data/build_v2_dataset.py
   ```

2. Train and select every model. The rerun was split over two GPUs:

   ```bash
   bash scripts/run_queue_v3_rmedu07.sh    # machine 1
   bash scripts/run_queue_v3_rmedu04.sh    # machine 2
   bash scripts/run_queue_v3b_rmedu07.sh   # machine 1, after seed 44 arrives
   ```

   On a single GPU, `run_queue_v3_rmedu07.sh` alone runs every step in sequence. The runs in the main
   comparison are `yolov8s_640_s{42,43,44}` and `yolo26s_640_s{42,43,44}`
   (640 px, up to 100 epochs, patience 30, Ultralytics `best.pt`) and
   `maskrcnn_orig800_s{42,43,44}` (800/1333 px, no augmentation, 30 epochs,
   AdamW lr 2e-4, 6 data-loader workers, checkpoint selected on validation
   mask mAP@0.50:0.95). The input-size comparison adds
   `maskrcnn_m640_s{42,43,44}` (480/640 px), `yolov8s_1280_s42`,
   `yolo26s_1280_s42` and `maskrcnn_m1280_s42` (960/1280 px).

3. Tables and figures:

   ```bash
   python src/analysis/tables_v2_seeds.py --device 0
   python scripts/eval_phaseC_yolo_test.py
   python figures/v2/export_pr_f1_csv.py
   python figures/v2/make_fig4_5_6_8.py
   python figures/v2/make_fig7.py
   python figures/v2/export_fig10_counts.py
   python figures/v2/make_fig10.py
   ```

   Training curves, confusion matrices, PR/F1 curves, the qualitative montage
   and the count comparison are per-run and use seed 42; the AP tables
   aggregate all three seeds.

> **Paths are hard-coded** to the machines the runs were executed on
> (`/home/rmedu-07/stomataAI`, `/home/rmedu-04/stomataAI`; older scripts
> `/home/rmedu2026/stomataAI`). Scripts are committed as they ran, for
> provenance. Edit the path constants at the top of each file, and `path:` in
> `configs/data_v2.yaml`, before running elsewhere.

## Methodological notes

**Checkpoint selection.** YOLO runs are evaluated at Ultralytics `best.pt`,
the epoch with the highest sum of validation box and mask mAP@0.50:0.95 (the
default fitness in Ultralytics 8.4, which also drives early stopping). Mask
R-CNN runs are evaluated at the epoch with the highest validation mask
mAP@0.50:0.95, which lands at epochs 3, 12 and 12 of 30 for the three seeds,
well before the end of training, so final-epoch evaluation would understate it.

**YOLO optimizer.** The runs pass `optimizer=auto lr0=0.01`. With fewer than
10,000 iterations, Ultralytics ignores `lr0` and uses AdamW with
lr = 0.002 x 5 / (4 + nc) = 0.001429 (nc = 3, because `data_v2.yaml` also
lists the empty `stomata` class), decaying linearly to 1% of that value.

**Seeds.** Each architecture is trained with seeds 42, 43 and 44. Differences
smaller than the reported standard deviations should not be read as
architectural differences; on pooled mask mAP@0.50:0.95 only the Mask R-CNN
advantage clearly exceeds run-to-run variation, and the input-size comparison
shows that most of it comes from the larger input.

**Counting.** The count comparison uses annotated and predicted guard-cell
counts on the test set (seed-42 YOLO26s-seg, confidence 0.25): R² = 0.451
(control) and 0.808 (drought) per image, 0.802 and 0.807 per plant. The model
overcounts in both treatments (682 vs 602 and 363 vs 275), so these are
associations, not evidence of interchangeability with manual counting.

## Citation

Nashiha NJ, Apon AI, Afrin F, Arrafi MA, Hasan MM, Rahman MA, Kashem MA,
Arman SE, Hossain MZ. *Stomatal phenotyping in chickpea (Cicer arietinum L.)
under drought stress using deep-learning instance-segmentation models.*
Manuscript under review.

Correspondence: zabed@du.ac.bd, shifatearman@du.ac.bd
