"""Load the released YAML with dataset paths anchored to the project root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path, **overrides):
    """Preserve upstream config merging, then resolve only dataset file paths."""
    from engine.core import YAMLConfig

    config = YAMLConfig(str(config_path), **overrides)
    for loader_name in ("train_dataloader", "val_dataloader"):
        dataset = config.yaml_cfg.get(loader_name, {}).get("dataset", {})
        for key in ("img_folder", "ann_file"):
            if key in dataset:
                path = Path(dataset[key])
                if not path.is_absolute():
                    dataset[key] = str(ROOT / path)
    return config
