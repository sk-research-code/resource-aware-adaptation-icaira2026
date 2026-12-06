"""
ONE-TIME held-out TEST-set evaluation of a run's val-selected checkpoint.

Selection hygiene: training selects the best checkpoint on VAL (best_stg*.pth).
This script touches the TEST set exactly once per run, at the end, to report
final generalization. Keep val-selection (collect_results.py) and test numbers
(this) strictly separate -- test numbers go to outputs/tables/results_test.csv.

It reuses the stock DetSolver eval path with the val loader repointed at the
test annotations, loading the fine-tuned checkpoint via the -t/tuning
mechanism (prefers the checkpoint's EMA weights). Launch via torchrun, same as
training (the backbone needs a process group even single-GPU).

Usage:
    python -m torch.distributed.run --nproc_per_node=1 --master_port=29540 \
        eval_test.py --strategy full --budget 10 --seed 0
    # optional: --ckpt best_stg1.pth  (default: best_stg2.pth if present else best_stg1.pth)
"""

import argparse
import csv
import json
import sys
from pathlib import Path

RESEARCH_ROOT = Path(__file__).parent.parent
REPO_ROOT = RESEARCH_ROOT / "RT-DETRv4"
sys.path.insert(0, str(REPO_ROOT))

from release_config import load_config  # noqa: E402
from engine.solver import TASKS  # noqa: E402
from engine.solver.det_engine import evaluate  # noqa: E402
from engine.misc import dist_utils  # noqa: E402

# DataLoader-worker crash fix: keep default file_descriptor sharing (no
# /dev/shm dependency) and raise the FD soft limit. See run_pilot_train.py.
import resource  # noqa: E402
_fd_soft, _fd_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, _fd_hard), _fd_hard))
import torch.multiprocessing as _torch_mp  # noqa: E402
_torch_mp.set_sharing_strategy("file_descriptor")

sys.path.insert(0, str(RESEARCH_ROOT / "experiment_tools"))
from verify_no_distillation import verify_no_distillation  # noqa: E402
from coco_metrics import COCO_METRIC_NAMES  # noqa: E402

CONFIG_PATH = RESEARCH_ROOT / "configs/hit_uav/rtv4_s_hituav.yml"
ANN_DIR = RESEARCH_ROOT / "dataset/HIT-UAV/annotations"
IMG_TEST = RESEARCH_ROOT / "dataset/HIT-UAV/images_test"
TEST_ANN = ANN_DIR / "instances_test.json"
RESULTS_TEST_CSV = RESEARCH_ROOT / "outputs/tables/results_test.csv"


def run_name(strategy, budget, seed):
    return f"rtv4_s_hituav_{strategy}_{budget}pct_seed{seed}"


def fix_pos_embed(model, device):
    import torch
    for name, module in model.named_modules():
        for attr in list(vars(module).keys()):
            if attr.startswith("pos_embed"):
                val = getattr(module, attr)
                if isinstance(val, torch.Tensor) and val.device != torch.device(device):
                    setattr(module, attr, val.to(device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", required=True, choices=["heads", "decoder_heads", "full"])
    ap.add_argument("--budget", type=int, required=True, choices=[10, 30, 100])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=None, help="checkpoint filename in the run dir")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=args.seed)

    run_dir = RESEARCH_ROOT / "runs" / run_name(args.strategy, args.budget, args.seed)
    if args.ckpt:
        ckpt = run_dir / args.ckpt
    else:
        ckpt = run_dir / "best_stg2.pth"
        if not ckpt.exists():
            ckpt = run_dir / "best_stg1.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"No checkpoint found for {run_dir} (looked for best_stg2/1.pth)")

    if not TEST_ANN.exists():
        raise FileNotFoundError(f"Test annotations missing: {TEST_ANN}")

    overrides = {
        "tuning": str(ckpt),
        "device": args.device,
        "output_dir": str(run_dir),
        # repoint the VAL loader at the TEST split -- this is the one-time test touch
        "val_dataloader": {"dataset": {
            "img_folder": str(IMG_TEST),
            "ann_file": str(TEST_ANN),
        }},
    }
    cfg = load_config(CONFIG_PATH, **overrides)

    _ = cfg.model
    fix_pos_embed(cfg.model, args.device)
    verify_no_distillation(cfg, cfg.model, cfg.criterion)

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.eval()  # _setup (loads tuning ckpt into model) + builds val(=test) loader + evaluator
    fix_pos_embed(dist_utils.de_parallel(solver.model), args.device)

    module = solver.model
    test_stats, _ = evaluate(module, solver.criterion, solver.postprocessor,
                             solver.val_dataloader, solver.evaluator, solver.device)
    ap12 = test_stats["coco_eval_bbox"]
    metrics = {name: round(ap12[i], 4) for i, name in enumerate(COCO_METRIC_NAMES)}

    print(f"[TEST] {run_name(args.strategy, args.budget, args.seed)} ({ckpt.name}) "
          f"AP={metrics['AP']} AP50={metrics['AP50']} AR100={metrics['AR100']}")

    if dist_utils.is_main_process():
        RESULTS_TEST_CSV.parent.mkdir(parents=True, exist_ok=True)
        cols = ["run", "strategy", "budget_pct", "seed", "ckpt", *COCO_METRIC_NAMES]
        row = {
            "run": run_name(args.strategy, args.budget, args.seed),
            "strategy": args.strategy, "budget_pct": args.budget,
            "seed": args.seed, "ckpt": ckpt.name, **metrics,
        }
        exists = RESULTS_TEST_CSV.exists()
        with RESULTS_TEST_CSV.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if not exists:
                w.writeheader()
            w.writerow(row)
        print(f"[TEST] appended to {RESULTS_TEST_CSV}")


if __name__ == "__main__":
    main()
