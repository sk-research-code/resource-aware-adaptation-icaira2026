"""Short controlled memory profile for one fine-tuning strategy.

This uses the same launcher/config/model/data path as the pilot, but runs only a
few epochs into outputs/memory_profile/. It is analysis-only and must not be
mixed with the 72-epoch result directories.
"""

import argparse
import json
import sys
from pathlib import Path

RESEARCH_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(RESEARCH_ROOT / "RT-DETRv4"))
sys.path.insert(0, str(RESEARCH_ROOT / "experiment_tools"))
sys.path.insert(0, str(Path(__file__).parent))

from engine.misc import dist_utils  # noqa: E402
from engine.solver import TASKS  # noqa: E402
from resource_logger import ResourceLogger  # noqa: E402
from run_pilot_train import (  # noqa: E402
    _fix_hybrid_encoder_pos_embed_device,
    apply_freeze_strategy,
    build_config,
    install_frozen_eval_guard,
    trainable_parameter_report,
)
from verify_no_distillation import verify_no_distillation  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True, choices=["heads", "decoder_heads", "full"])
    parser.add_argument("--budget", type=int, default=10, choices=[10])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.epochs < 2:
        raise ValueError("Use at least 2 epochs so the profile includes repeated train/eval cycles")

    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=args.seed)
    output_dir = RESEARCH_ROOT / "outputs/memory_profile" / (
        f"{args.strategy}_{args.budget}pct_seed{args.seed}_{args.epochs}epochs"
    )
    cfg = build_config(args.strategy, args.budget, args.seed, args.epochs, args.device,
                       output_dir=output_dir)

    model = cfg.model
    _fix_hybrid_encoder_pos_embed_device(model, args.device)
    apply_freeze_strategy(model, args.strategy)
    install_frozen_eval_guard(model)
    report = trainable_parameter_report(model, args.strategy)
    verify_no_distillation(cfg, model, cfg.criterion)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "profile_config.json").write_text(json.dumps({
        "strategy": args.strategy,
        "budget": args.budget,
        "seed": args.seed,
        "epochs": args.epochs,
        "device": args.device,
        "trainable_parameters": report["trainable_parameters"],
        "total_parameters": report["total_parameters"],
        "trainable_percent": report["trainable_percent"],
        "measurement": "torch.cuda.reset_peak_memory_stats before solver.fit; "
                       "max_memory_allocated and max_memory_reserved after solver.fit",
    }, indent=2))

    resource_logger = ResourceLogger(
        args.strategy, args.budget, args.seed, device=args.device
    )
    resource_logger.reset_peak_memory()
    resource_logger.start_wall_clock()
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.fit()
    resource_logger.stop_wall_clock()
    resource_logger.save(output_dir / "resource_metrics.json", extra={
        "profile": True,
        "epochs_requested": args.epochs,
        "trainable_parameters": report["trainable_parameters"],
        "total_parameters": report["total_parameters"],
        "trainable_percent": report["trainable_percent"],
    })
    print(f"[PROFILE] wrote {output_dir / 'resource_metrics.json'}")


if __name__ == "__main__":
    main()
