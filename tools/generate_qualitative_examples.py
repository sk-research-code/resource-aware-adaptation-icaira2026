"""
Generate qualitative HIT-UAV test examples for the paper.

For each fixed test image, renders the same original scene as:
  Ground Truth | Heads 10% | Decoder+Heads 10% | Full 10% | Full 100%

Models use the seed-0, validation-selected checkpoint used by the held-out
TEST evaluation. Predictions are generated one model at a time to keep GPU
memory bounded. The renderer preserves the original 640x512 geometry and
uses one fixed confidence threshold across every model/image.

Default fixed scenes:
  2340: ordinary mixed-scale representative scene (6 objects)
  2378: difficult dense-small scene (31 tiny objects)
  2690: dense mixed-scale scene (31 objects)

Usage (the repo requires torchrun even for one GPU):
    python -m torch.distributed.run --nproc_per_node=1 --master_port=29660 \
        generate_qualitative_examples.py --device cuda:0

Outputs:
  outputs/qualitative_examples/scene_<id>_comparison.png
  outputs/qualitative_examples/scene_<id>_<view>.png
  outputs/qualitative_examples/qualitative_grid.png
  outputs/qualitative_examples/manifest.json
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import torch  # noqa: E402
import torchvision.transforms as T  # noqa: E402

RESEARCH_ROOT = Path(__file__).parent.parent
REPO_ROOT = RESEARCH_ROOT / "RT-DETRv4"
sys.path.insert(0, str(REPO_ROOT))

from release_config import load_config  # noqa: E402
from engine.misc import dist_utils  # noqa: E402

CONFIG_PATH = RESEARCH_ROOT / "configs/hit_uav/rtv4_s_hituav.yml"
TEST_ANN = RESEARCH_ROOT / "dataset/HIT-UAV/annotations/instances_test.json"
TEST_IMAGES = RESEARCH_ROOT / "dataset/HIT-UAV/images_test"
OUTPUT_DIR = RESEARCH_ROOT / "outputs/qualitative_examples"

CLASS_NAMES = {0: "Person", 1: "Car", 2: "Bicycle", 3: "OtherVehicle"}
CLASS_COLORS = {
    0: (235, 64, 52),    # red
    1: (34, 139, 230),   # blue
    2: (38, 166, 91),    # green
    3: (226, 139, 30),   # orange
}

SCENE_SPECS = {
    2340: {
        "label": "ordinary_mixed_scale",
        "description": "ordinary representative scene; six mixed-scale objects",
    },
    2378: {
        "label": "difficult_dense_small",
        "description": "difficult dense-small scene; 31 tiny objects",
    },
    2690: {
        "label": "dense_mixed_scale",
        "description": "dense mixed-scale scene; 31 objects",
    },
}

MODEL_SPECS = {
    "heads_10": {
        "label": "Heads 10%",
        "run_dir": "rtv4_s_hituav_heads_10pct_seed0",
    },
    "decoder_heads_10": {
        "label": "Decoder+Heads 10%",
        "run_dir": "rtv4_s_hituav_decoder_heads_10pct_seed0",
    },
    "full_10": {
        "label": "Full 10%",
        "run_dir": "rtv4_s_hituav_full_10pct_seed0",
    },
    "full_100": {
        "label": "Full 100%",
        "run_dir": "rtv4_s_hituav_full_100pct_seed0",
    },
}

VIEW_ORDER = ["ground_truth", *MODEL_SPECS]
VIEW_LABELS = {"ground_truth": "Ground Truth"}
VIEW_LABELS.update({key: value["label"] for key, value in MODEL_SPECS.items()})


def load_coco():
    data = json.loads(TEST_ANN.read_text())
    images = {image["id"]: image for image in data["images"]}
    anns = {image_id: [] for image_id in images}
    for ann in data["annotations"]:
        anns.setdefault(ann["image_id"], []).append(ann)
    return images, anns


def checkpoint_for(run_dir: Path) -> Path:
    best2 = run_dir / "best_stg2.pth"
    best1 = run_dir / "best_stg1.pth"
    checkpoint = best2 if best2.exists() else best1
    if not checkpoint.exists():
        raise FileNotFoundError(f"No best checkpoint in {run_dir}")
    return checkpoint


def fix_pos_embed_device(model, device):
    """Move HybridEncoder's upstream plain-attribute positional embedding."""
    for module_name, module in model.named_modules():
        for attr in list(vars(module)):
            if not attr.startswith("pos_embed"):
                continue
            value = getattr(module, attr)
            if isinstance(value, torch.Tensor) and value.device != torch.device(device):
                setattr(module, attr, value.to(device))


def load_model(checkpoint: Path, device: str):
    # Prevent the backbone's optional ImageNet download; the fine-tuning
    # checkpoint supplies the complete model state.
    cfg = load_config(CONFIG_PATH, device=device)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    model = cfg.model
    state = torch.load(checkpoint, map_location="cpu")
    state = state["ema"]["module"] if "ema" in state else state["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys in {checkpoint}: {unexpected[:5]}")
    if missing:
        print(f"  checkpoint missing keys ({len(missing)}): {missing[:3]}")

    model = model.deploy().to(device)
    fix_pos_embed_device(model, device)
    model.eval()
    postprocessor = cfg.postprocessor.deploy().to(device)
    return model, postprocessor


def predict(model, postprocessor, image_path: Path, device: str):
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    tensor = T.Resize((640, 640))(T.ToTensor()(image)).unsqueeze(0).to(device)
    original_size = torch.tensor([[width, height]], device=device)
    with torch.inference_mode():
        raw = model(tensor)
        labels, boxes, scores = postprocessor(raw, original_size)
    return image, {
        "labels": labels[0].detach().cpu().tolist(),
        "boxes": boxes[0].detach().cpu().tolist(),
        "scores": scores[0].detach().cpu().tolist(),
    }


def ground_truth(image, annotations):
    width, height = image.size
    boxes, labels = [], []
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        boxes.append([x, y, x + w, y + h])
        labels.append(ann["category_id"])
    return {"labels": labels, "boxes": boxes, "scores": [1.0] * len(boxes)}


def draw_panel(image, detections, title, threshold, is_ground_truth=False):
    rendered = image.copy()
    draw = ImageDraw.Draw(rendered)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        font = ImageFont.load_default()

    kept = 0
    for label, box, score in zip(
        detections["labels"], detections["boxes"], detections["scores"]
    ):
        if not is_ground_truth and score < threshold:
            continue
        kept += 1
        color = CLASS_COLORS.get(int(label), (255, 255, 255))
        box = [round(float(v)) for v in box]
        draw.rectangle(box, outline=color, width=2)
        tag = f"{CLASS_NAMES.get(int(label), label)}" if is_ground_truth else \
            f"{CLASS_NAMES.get(int(label), label)} {score:.2f}"
        left, top, right, bottom = draw.textbbox((box[0], box[1]), tag, font=font)
        draw.rectangle((left, top, right + 2, bottom + 1), fill=color)
        draw.text((left + 1, top), tag, fill=(255, 255, 255), font=font)

    return rendered, kept


def save_single_panel(image, output_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.imshow(image)
    ax.set_title(title, fontweight="bold")
    ax.axis("off")
    fig.tight_layout(pad=0.5)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_comparison(panels, scene_id, output_path):
    fig, axes = plt.subplots(1, len(VIEW_ORDER), figsize=(24, 5.4))
    for ax, view in zip(axes, VIEW_ORDER):
        ax.imshow(panels[view]["image"])
        ax.set_title(f"{VIEW_LABELS[view]}\n{panels[view]['count']} boxes", fontsize=11,
                     fontweight="bold")
        ax.axis("off")
    fig.suptitle(f"HIT-UAV test image {scene_id}: qualitative fine-tuning comparison",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_grid(all_panels, output_path):
    scene_ids = list(all_panels)
    fig, axes = plt.subplots(len(scene_ids), len(VIEW_ORDER),
                             figsize=(24, 5.2 * len(scene_ids)))
    if len(scene_ids) == 1:
        axes = [axes]
    for row_axes, scene_id in zip(axes, scene_ids):
        for ax, view in zip(row_axes, VIEW_ORDER):
            ax.imshow(all_panels[scene_id][view]["image"])
            ax.set_title(f"{VIEW_LABELS[view]}\n{all_panels[scene_id][view]['count']} boxes",
                         fontsize=10, fontweight="bold")
            ax.axis("off")
        row_axes[0].set_ylabel(f"Image {scene_id}", fontsize=13, fontweight="bold")
    fig.suptitle("RT-DETRv4-S qualitative test examples on HIT-UAV",
                 fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score-threshold", type=float, default=0.40)
    parser.add_argument("--max-detections", type=int, default=40)
    parser.add_argument("--image-id", type=int, action="append", dest="image_ids")
    args = parser.parse_args()

    # The upstream backbone calls torch.distributed.get_rank() even for a
    # single-GPU inference process; mirror the training/eval entry points.
    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=0)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if dist_utils.is_main_process():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images, annotations = load_coco()
    image_ids = args.image_ids or list(SCENE_SPECS)
    for image_id in image_ids:
        if image_id not in images:
            raise KeyError(f"Test image id {image_id} not found in {TEST_ANN}")

    manifest = {
        "score_threshold": args.score_threshold,
        "max_detections": args.max_detections,
        "test_annotation": str(TEST_ANN),
        "scenes": {},
        "models": {},
    }

    # Ground truth and source images are independent of the model loop.
    all_panels = {}
    for image_id in image_ids:
        image_info = images[image_id]
        image_path = TEST_IMAGES / image_info["file_name"]
        image = Image.open(image_path).convert("RGB")
        gt = ground_truth(image, annotations[image_id])
        rendered, count = draw_panel(image, gt, "Ground Truth", args.score_threshold, True)
        all_panels[image_id] = {"ground_truth": {"image": rendered, "count": count}}
        manifest["scenes"][str(image_id)] = {
            **SCENE_SPECS.get(image_id, {"label": "custom", "description": "custom scene"}),
            "file_name": image_info["file_name"],
            "width": image_info["width"],
            "height": image_info["height"],
            "ground_truth_count": len(gt["boxes"]),
            "rendered_prediction_counts": {},
        }

    for model_key, spec in MODEL_SPECS.items():
        run_dir = RESEARCH_ROOT / "runs" / spec["run_dir"]
        checkpoint = checkpoint_for(run_dir)
        print(f"loading {spec['label']}: {checkpoint.name}")
        model, postprocessor = load_model(checkpoint, args.device)
        manifest["models"][model_key] = {
            "label": spec["label"],
            "run_dir": spec["run_dir"],
            "checkpoint": checkpoint.name,
        }

        for image_id in image_ids:
            image_info = images[image_id]
            image_path = TEST_IMAGES / image_info["file_name"]
            image, detections = predict(model, postprocessor, image_path, args.device)
            # Keep the visualization readable on the dense scene while making
            # the filter deterministic: score desc, then cap at max-detections.
            order = sorted(range(len(detections["scores"])),
                           key=lambda i: detections["scores"][i], reverse=True)
            order = order[:args.max_detections]
            detections = {k: [detections[k][i] for i in order] for k in detections}
            rendered, count = draw_panel(image, detections, spec["label"], args.score_threshold)
            all_panels[image_id][model_key] = {"image": rendered, "count": count}
            manifest["scenes"][str(image_id)]["rendered_prediction_counts"][model_key] = count

        del model, postprocessor
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    if not dist_utils.is_main_process():
        return

    for image_id, panels in all_panels.items():
        for view in VIEW_ORDER:
            output = OUTPUT_DIR / f"scene_{image_id}_{view}.png"
            save_single_panel(panels[view]["image"], output, VIEW_LABELS[view])
        save_comparison(panels, image_id, OUTPUT_DIR / f"scene_{image_id}_comparison.png")
    save_grid(all_panels, OUTPUT_DIR / "qualitative_grid.png")
    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote qualitative examples to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
