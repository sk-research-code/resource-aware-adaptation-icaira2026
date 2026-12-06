"""
Training launcher for the 11-run HIT-UAV fine-tuning study. Wraps the stock
RT-DETRv4 YAMLConfig + DetSolver WITHOUT modifying the cloned repo at all --
freeze strategy is applied to the model's requires_grad flags after
construction but before the solver builds its optimizer, which the solver's
own `get_optim_params` already filters on requires_grad. See
experiment_tools/freeze_strategies.py for why this integration is safe
(confirmed by reading _solver.py: train() calls _setup() [loads tuning
checkpoint into the already-built, already-frozen model] THEN builds the
optimizer from cfg.optimizer).

Usage:
    python -m torch.distributed.run --nproc_per_node=1 tools/run_pilot_train.py \
        --strategy heads --budget 10 --seed 0 --smoke-test
"""

import argparse
import json
import sys
from pathlib import Path

RESEARCH_ROOT = Path(__file__).parent.parent
REPO_ROOT = RESEARCH_ROOT / "RT-DETRv4"
sys.path.insert(0, str(REPO_ROOT))

from engine.core import YAMLConfig  # noqa: E402
from release_config import load_config  # noqa: E402
from engine.solver import TASKS  # noqa: E402
from engine.misc import dist_utils  # noqa: E402
import engine.solver.det_solver as det_solver_module  # noqa: E402

# DataLoader-worker crash fix (took 3 iterations to get right):
#   - Default file_descriptor sharing + ulimit -n=1024 -> workers accumulate FDs
#     and die "exited unexpectedly" at a random epoch (FD exhaustion).
#   - Switching to file_system sharing instead -> workers back tensors with
#     /dev/shm files, but /dev/shm is only 1.9GB, so two CONCURRENT runs hit
#     "Bus error: out of shared memory".
#   - CORRECT FIX: keep the default file_descriptor strategy (no /dev/shm
#     dependency) and RAISE the FD soft limit (hard limit here is 1048576, so
#     65536 is safe). Done in-process via resource so it holds regardless of
#     how the script is launched, and child workers inherit it.
import resource  # noqa: E402
_fd_soft, _fd_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, _fd_hard), _fd_hard))
import torch.multiprocessing as _torch_mp  # noqa: E402
_torch_mp.set_sharing_strategy("file_descriptor")


def _safe_stats(cfg, input_shape=(1, 3, 640, 640)):
    """Replaces engine.misc.profiler_utils.stats for this launcher only
    (monkeypatched below, repo file untouched). The stock stats() does
    `copy.deepcopy(cfg.model)` then calls calflops.calculate_flops with a
    CPU-created dummy input against a CUDA model -> device mismatch crash on
    single-GPU non-DDP-trained runs. It's a pure reporting utility (FLOPs/
    MACs/param count for a printed log line); we already compute and save
    trainable/total param counts ourselves via trainable_parameter_report,
    so skipping this is zero loss of information that actually matters.
    """
    n_params = sum(p.numel() for p in cfg.model.parameters())
    return n_params, {"FLOPs/MACs profiling skipped (see run_pilot_train._safe_stats)": ""}


det_solver_module.stats = _safe_stats

sys.path.insert(0, str(RESEARCH_ROOT / "experiment_tools"))
from freeze_strategies import (  # noqa: E402
    apply_freeze_strategy,
    install_frozen_eval_guard,
    trainable_parameter_report,
)
from verify_no_distillation import verify_no_distillation  # noqa: E402
from resource_logger import ResourceLogger  # noqa: E402

CONFIG_PATH = RESEARCH_ROOT / "configs/hit_uav/rtv4_s_hituav.yml"
CHECKPOINT_PATH = RESEARCH_ROOT / "checkpoints/rtv4_hgnetv2_s_coco.pth"
ANN_DIR = RESEARCH_ROOT / "dataset/HIT-UAV/annotations"


def _fix_hybrid_encoder_pos_embed_device(model, device: str) -> None:
    """Upstream gap: HybridEncoder._reset_parameters() builds `pos_embed{idx}`
    as a plain Python attribute (not a registered buffer -- the buffer
    registration line is literally commented out in the repo) at CPU
    construction time. model.to(device) never moves plain attributes, so
    eval-mode forward (which reads this cached attribute instead of
    rebuilding it fresh like train-mode does) crashes with a device
    mismatch. Move any such attribute onto the right device once, right
    after the model is built -- cheaper and safer than patching the repo.
    """
    import torch
    fixed = []
    for name, module in model.named_modules():
        for attr in list(vars(module).keys()):
            if attr.startswith("pos_embed"):
                val = getattr(module, attr)
                if isinstance(val, torch.Tensor) and val.device != torch.device(device):
                    setattr(module, attr, val.to(device))
                    fixed.append(f"{name}.{attr}")
    if fixed:
        print(f"[_fix_hybrid_encoder_pos_embed_device] moved to {device}: {fixed}")


def run_name(strategy: str, budget: int, seed: int) -> str:
    return f"rtv4_s_hituav_{strategy}_{budget}pct_seed{seed}"


BATCH_SIZE = 32  # pinned in dataset_hit_uav.yml (train total_batch_size)


def compute_schedule(epochs: int, n_train_images: int, batch_size: int = BATCH_SIZE) -> dict:
    """Derive a real warmup -> flat -> cosine -> no-aug schedule scaled to the
    epoch count and dataset size.

    Why this is computed here and not hard-coded in YAML: the inherited D-FINE
    base sets flat_epoch=4e6 + lr_gamma=1 (constant LR forever), and warmup_iter
    is an ITERATION count sized for COCO (~1800 it/epoch) -- at our 10% budget
    (~6 it/epoch) a fixed warmup_iter=200 would be ~33 epochs of warmup. So we
    scale everything off iters/epoch. Ratios mirror the official RTv4-S recipe
    (132ep: flat~48%, no_aug~9%).
    """
    iters_per_epoch = max(1, n_train_images // batch_size)  # drop_last=True
    warmup_epochs = 2  # short: we fine-tune from a checkpoint
    flat_epoch = round(0.5 * epochs)
    no_aug_epoch = max(4, round(epochs / 9)) if epochs >= 8 else 0
    aug_stop_epoch = max(1, epochs - no_aug_epoch)
    warmup_iter = max(1, round(warmup_epochs * iters_per_epoch))
    return {
        "iters_per_epoch": iters_per_epoch,
        "warmup_iter": warmup_iter,
        "flat_epoch": flat_epoch,
        "no_aug_epoch": no_aug_epoch,
        "aug_stop_epoch": aug_stop_epoch,
    }


def build_config(
    strategy: str, budget: int, seed: int, epochs: int, device: str,
    *, output_dir: Path | None = None,
) -> YAMLConfig:
    ann_file = ANN_DIR / f"instances_train_{budget}_seed{seed}.json" if budget != 100 \
        else ANN_DIR / "instances_train_100.json"
    if not ann_file.exists():
        raise FileNotFoundError(
            f"Budget annotation file not found: {ann_file}\n"
            f"Build it first, e.g.:\n"
            f"  python data_tools/create_subset.py --budget {budget/100:.2f} --seed {seed}\n"
            f"  python data_tools/build_budget_annotations.py --budget {budget} --seed {seed}"
        )
    n_train = len(json.loads(ann_file.read_text())["images"])
    sched = compute_schedule(epochs, n_train)
    print(f"[schedule] epochs={epochs} n_train={n_train} iters/epoch={sched['iters_per_epoch']} "
          f"warmup_iter={sched['warmup_iter']} flat_epoch={sched['flat_epoch']} "
          f"no_aug_epoch={sched['no_aug_epoch']} aug_stop_epoch={sched['aug_stop_epoch']}")
    if output_dir is None:
        output_dir = RESEARCH_ROOT / "runs" / run_name(strategy, budget, seed)
    overrides = {
        "tuning": str(CHECKPOINT_PATH),
        "output_dir": str(output_dir),
        "epoches": epochs,
        "device": device,
        "seed": seed,
        "warmup_iter": sched["warmup_iter"],
        "flat_epoch": sched["flat_epoch"],
        "no_aug_epoch": sched["no_aug_epoch"],
        "train_dataloader": {
            "dataset": {
                "ann_file": str(ann_file),
                "transforms": {"policy": {"epoch": sched["aug_stop_epoch"]}},
            },
            "collate_fn": {"stop_epoch": sched["aug_stop_epoch"]},
        },
    }
    return load_config(CONFIG_PATH, **overrides)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True, choices=["heads", "decoder_heads", "full"])
    parser.add_argument("--budget", type=int, required=True, choices=[10, 30, 100])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None, help="override epoches (default: 72, or 1 for --smoke-test)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--smoke-test", action="store_true", help="1-epoch dry run to verify wiring, not a real result")
    args = parser.parse_args()

    # Matches train.py: the codebase assumes a process group exists even for
    # a single-GPU run (e.g. hgnetv2.py calls torch.distributed.get_rank()
    # unconditionally to gate pretrained-weight download/print statements).
    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=args.seed)

    epochs = args.epochs if args.epochs is not None else (1 if args.smoke_test else 72)

    output_dir = None
    if args.smoke_test:
        run = run_name(args.strategy, args.budget, args.seed)
        output_dir = RESEARCH_ROOT / "runs" / "smoke" / run
    cfg = build_config(args.strategy, args.budget, args.seed, epochs, args.device,
                       output_dir=output_dir)

    # Build + freeze the model BEFORE the solver's optimizer is constructed.
    model = cfg.model
    _fix_hybrid_encoder_pos_embed_device(model, args.device)
    apply_freeze_strategy(model, args.strategy)
    # Keep frozen norm layers in eval() on every forward pass -- the stock
    # solver calls model.train() each epoch, which would otherwise let the
    # encoder/decoder's plain nn.BatchNorm2d running stats drift toward the
    # target domain and silently contaminate the 'frozen' conditions.
    install_frozen_eval_guard(model)
    report = trainable_parameter_report(model, args.strategy)
    print(f"[{args.strategy}] trainable {report['trainable_parameters']:,} / "
          f"{report['total_parameters']:,} params ({report['trainable_percent']}%)")

    # Hard-fail immediately if distillation is somehow still wired in.
    verify_no_distillation(cfg, model, cfg.criterion)

    out_dir = Path(cfg.yaml_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trainable_parameters.json").write_text(json.dumps(
        {k: v for k, v in report.items() if not k.endswith("_names")}, indent=2))
    (out_dir / "command.txt").write_text(" ".join(sys.argv))

    resource_logger = ResourceLogger(args.strategy, args.budget, args.seed, device=args.device)
    resource_logger.reset_peak_memory()
    resource_logger.start_wall_clock()

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    if args.smoke_test:
        print("=== SMOKE TEST: 1 epoch, verifying wiring only, not a real result ===")
    solver.fit()

    resource_logger.stop_wall_clock()
    resource_logger.save(out_dir / "resource_metrics.json", extra={
        "trainable_parameters": report["trainable_parameters"],
        "total_parameters": report["total_parameters"],
        "trainable_percent": report["trainable_percent"],
        "smoke_test": args.smoke_test,
    })
    print(f"Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
