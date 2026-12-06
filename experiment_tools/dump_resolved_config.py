"""Dump the resolved effective training configuration used by the pilot."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "RT-DETRv4"))
sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))

from run_pilot_train import BATCH_SIZE, build_config, compute_schedule  # noqa: E402
from engine.data.dataloader import generate_scales  # noqa: E402

JSON_OUT = ROOT / "outputs/notes/resolved_training_config.json"
MD_OUT = ROOT / "outputs/notes/resolved_training_config.md"


def resolve_budget(budget):
    cfg = build_config("full", budget, 0, 72, "cuda:0")
    y = cfg.yaml_cfg
    train = y["train_dataloader"]
    val = y["val_dataloader"]
    schedule = compute_schedule(72, 203 if budget == 10 else 2029, BATCH_SIZE)
    collate = train["collate_fn"]
    return {
        "budget": budget,
        "seed": 0,
        "train_annotation": train["dataset"]["ann_file"],
        "train_images": 203 if budget == 10 else 2029,
        "epochs": y["epoches"],
        "train_total_batch_size": train["total_batch_size"],
        "val_total_batch_size": val["total_batch_size"],
        "gradient_accumulation": 1,
        "train_num_workers": train["num_workers"],
        "val_num_workers": val["num_workers"],
        "drop_last_train": train["drop_last"],
        "input_size_fixed_resize": train["dataset"]["transforms"]["ops"][5]["size"],
        "multi_scale_base_size": collate["base_size"],
        "multi_scale_sizes": generate_scales(collate["base_size"], collate["base_size_repeat"]),
        "multi_scale_stop_epoch": collate["stop_epoch"],
        "train_transform_ops": [op["type"] for op in train["dataset"]["transforms"]["ops"]],
        "augmentation_parameters": {
            "RandomPhotometricDistort_p": 0.5,
            "RandomZoomOut_fill": 0,
            "RandomIoUCrop_p": 0.8,
            "RandomHorizontalFlip": True,
            "augmentation_stop_epoch": train["dataset"]["transforms"]["policy"]["epoch"],
            "policy_ops_removed_at_stop": train["dataset"]["transforms"]["policy"]["ops"],
            "mixup_probability": collate.get("mixup_prob", 0.0),
        },
        "amp": {
            "use_amp": y["use_amp"],
            "grad_scaler_enabled": y["scaler"]["enabled"],
            "ema_enabled": y["use_ema"],
            "ema_decay": y["ema"]["decay"],
        },
        "optimizer": y["optimizer"],
        "schedule": {
            "scheduler": y["lrsheduler"],
            "lr_gamma": y["lr_gamma"],
            "warmup_iter": y["warmup_iter"],
            "flat_epoch": y["flat_epoch"],
            "no_aug_epoch": y["no_aug_epoch"],
            "augmentation_stop_epoch": train["dataset"]["transforms"]["policy"]["epoch"],
            "iters_per_epoch": schedule["iters_per_epoch"],
            "base_lr": y["optimizer"]["lr"],
            "base_lr_min_after_gamma": y["optimizer"]["lr"] * y["lr_gamma"],
            "warmup_style": "linear warmup over warmup_iter iterations",
            "decay_style": "flat then cosine to lr_gamma * base LR",
        },
        "clip_max_norm": y["clip_max_norm"],
        "eval_spatial_size": y["eval_spatial_size"],
    }


def markdown(snapshot):
    b10, b100 = snapshot["budgets"]
    lines = [
        "# Resolved training configuration",
        "",
        "This is extracted from the effective `YAMLConfig` built by",
        "`tools/run_pilot_train.py`, not just from the inherited YAML fragments.",
        "The 11 completed runs used the same settings below, with the annotation",
        "file and warmup iteration count changing by budget.",
        "",
        "## Hardware and process topology",
        "",
        "- Hardware available: **2 × NVIDIA V100 32 GB**.",
        "- GPUs per training run: **1** (`torchrun --nproc_per_node=1`; world size 1).",
        "- The campaign used two independent one-GPU lanes concurrently; it was not",
        "  distributed data-parallel training across both GPUs.",
        "- AMP/mixed precision: **enabled** (`torch.autocast` + `GradScaler`).",
        "- Gradient accumulation: **none**; one optimizer update per DataLoader batch.",
        "",
        "## Core settings",
        "",
        "| Setting | Resolved value |\n|---|---|",
        "| Model input | Fixed dataset resize to 640×640; train-time collate multi-scale |",
        f"| Train batch | {b10['train_total_batch_size']} images per optimizer update (both budgets) |",
        f"| Validation batch | {b10['val_total_batch_size']} |",
        f"| Epochs | {b10['epochs']} |",
        f"| Optimizer | AdamW; betas {b10['optimizer']['betas']}; global weight decay {b10['optimizer']['weight_decay']} |",
        f"| Base LR | {b10['optimizer']['lr']} (backbone parameter groups use {b10['optimizer']['params'][0]['lr']}) |",
        f"| Gradient clipping | max norm {b10['clip_max_norm']} |",
        "| EMA | enabled, decay 0.9999 |",
        "| Scheduler | flatcosine; linear warmup, flat phase, cosine decay |",
        "",
        "## Budget-specific resolved values",
        "",
        "| Budget | Train images | Iterations/epoch | Warmup iterations | Flat epoch | No-aug epoch | Augmentation stop |\n|---:|---:|---:|---:|---:|---:|---:|",
        f"| 10% | {b10['train_images']} | {b10['schedule']['iters_per_epoch']} | {b10['schedule']['warmup_iter']} | {b10['schedule']['flat_epoch']} | {b10['schedule']['no_aug_epoch']} | {b10['schedule']['augmentation_stop_epoch']} |",
        f"| 100% | {b100['train_images']} | {b100['schedule']['iters_per_epoch']} | {b100['schedule']['warmup_iter']} | {b100['schedule']['flat_epoch']} | {b100['schedule']['no_aug_epoch']} | {b100['schedule']['augmentation_stop_epoch']} |",
        "The actual train annotation files were `instances_train_10_seed{0,1,2}.json`",
        "for the 10% cells and `instances_train_100.json` for the 100% cells.",
        "",
        "## Augmentation and input scale",
        "",
        "The resolved per-image train transform chain was:",
        "",
        "```text",
        "RandomPhotometricDistort(p=0.5)",
        "RandomZoomOut(fill=0)",
        "RandomIoUCrop(p=0.8)",
        "SanitizeBoundingBoxes(min_size=1)",
        "RandomHorizontalFlip",
        "Resize([640, 640])",
        "SanitizeBoundingBoxes(min_size=1)",
        "ConvertPILImage(dtype=float32, scale=True)",
        "ConvertBoxes(fmt=cxcywh, normalize=True)",
        "```",
        "",
        "The collate function sampled training sizes from **480, 512, 544, 576,",
        "608, 640, ..., 800 pixels** (640 repeated 20 times in the scale list),",
        "until epoch 64; it then stopped multi-scale and used 640×640. The",
        "configured MixUp probability was 0.0. The source config's policy list",
        "mentions Mosaic, but Mosaic is not in the resolved transform chain used",
        "by these runs; it should not be claimed in the paper's augmentation list.",
        "",
        "The complete structured snapshot is `resolved_training_config.json`.",
        "",
    ]
    return "\n".join(lines)


def main():
    snapshot = {
        "hardware": {"gpus_available": 2, "gpu_model": "NVIDIA V100 32GB", "gpus_per_run": 1},
        "process": {"launcher": "torch.distributed.run", "nproc_per_node": 1, "gradient_accumulation": 1},
        "budgets": [resolve_budget(10), resolve_budget(100)],
    }
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(snapshot, indent=2))
    MD_OUT.write_text(markdown(snapshot))
    print(f"wrote {JSON_OUT}")
    print(f"wrote {MD_OUT}")


if __name__ == "__main__":
    main()
