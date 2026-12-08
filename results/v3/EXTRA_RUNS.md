# Input-size runs (8 Dec 2026)

Reported in the manuscript as Table 5. Test-set scores on the combined test split (76 images).
Mask R-CNN: checkpoint chosen on validation mask AP50:95, then scored on test.
YOLO: best.pt (best epoch by box+mask mAP50-95 on validation), scored on test at the training image size
(scripts/eval_phaseC_yolo_test.py -> tables/phaseC_yolo_test_seed42.json).

| Run | Size | Ckpt | Box AP50 | Box AP50:95 | Mask AP50 | Mask AP50:95 | Guard mask AP | Pore mask AP |
|---|---|---|---|---|---|---|---|---|
| Mask R-CNN orig800 s42 (paper) | 800/1333 | ep 3 | 0.569 | 0.422 | 0.552 | 0.428 | 0.809 | 0.046 |
| Mask R-CNN orig800 s43 (paper) | 800/1333 | ep 12 | 0.623 | 0.443 | 0.593 | 0.440 | 0.793 | 0.087 |
| Mask R-CNN orig800 s44 (paper) | 800/1333 | ep 12 | 0.648 | 0.443 | 0.583 | 0.443 | 0.799 | 0.087 |
| Mask R-CNN m640 s42 | 480/640 + aug | ep 14 | 0.454 | 0.391 | 0.453 | 0.402 | 0.804 | 0.000 |
| Mask R-CNN m640 s43 | 480/640 + aug | ep 8 | 0.464 | 0.394 | 0.463 | 0.407 | 0.814 | 0.000 |
| Mask R-CNN m640 s44 | 480/640 + aug | ep 6 | 0.464 | 0.396 | 0.463 | 0.408 | 0.816 | 0.000 |
| Mask R-CNN m1280 s42 | 960/1280 | ep 12 | 0.685 | 0.471 | 0.606 | 0.459 | 0.821 | 0.098 |
| YOLOv8s-seg 640 s42 (paper) | 640 | ep 38 | 0.636 | 0.459 | 0.601 | 0.383 | 0.699 | 0.066 |
| YOLOv8s-seg 1280 s42 | 1280 | ep 47 | 0.677 | 0.499 | 0.635 | 0.438 | 0.762 | 0.114 |
| YOLO26s-seg 640 s42 (paper) | 640 | ep 100 | 0.653 | 0.476 | 0.593 | 0.383 | 0.695 | 0.071 |
| YOLO26s-seg 1280 s42 | 1280 | ep 90 | 0.663 | 0.498 | 0.633 | 0.441 | 0.775 | 0.107 |
