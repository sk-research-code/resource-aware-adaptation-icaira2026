"""
Canonical COCO bbox summary metric names, in the exact order pycocotools /
RT-DETRv4 emit them in `test_coco_eval_bbox` (a 12-element list per epoch in
each run's log.txt). Single source of truth so collect_results, make_figures,
and eval_test never drift on ordering.
"""

COCO_METRIC_NAMES = [
    "AP",          # 0  AP @[IoU=0.50:0.95 | area=all | maxDets=100]
    "AP50",        # 1  AP @[IoU=0.50]
    "AP75",        # 2  AP @[IoU=0.75]
    "AP_small",    # 3
    "AP_medium",   # 4
    "AP_large",    # 5
    "AR1",         # 6  AR @[maxDets=1]
    "AR10",        # 7  AR @[maxDets=10]
    "AR100",       # 8  AR @[maxDets=100]
    "AR_small",    # 9
    "AR_medium",   # 10
    "AR_large",    # 11
]

PRIMARY_METRIC_INDEX = 0  # AP@[.5:.95] -- the number we select checkpoints on
