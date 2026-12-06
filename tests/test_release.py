"""Dependency-free packaging and data-conversion regression checks."""

import csv
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent


def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReleaseTests(unittest.TestCase):
    def test_released_subsets(self):
        for seed in range(3):
            ids = json.loads((ROOT / f"splits/train_10_seed{seed}_ids.json").read_text())
            self.assertEqual(len(ids), 203)
            self.assertEqual(len(set(ids)), 203)

    def test_reference_result_counts(self):
        for name, expected in (("results_val.csv", 11), ("results_test.csv", 11),
                               ("results_per_class_test.csv", 44),
                               ("results_val_curves.csv", 792)):
            with (ROOT / "artifacts/tables" / name).open(encoding="utf-8", newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), expected)

    def test_conversion_drops_dontcare(self):
        converter = load_module("converter", "data_tools/convert_to_coco.py")
        raw = {
            "images": [{"id": 1, "filename": "example.jpg", "width": 10, "height": 10}],
            "annotation": [
                {"id": 1, "image_id": 1, "category_id": 0, "bbox": [1, 1, 2, 2]},
                {"id": 2, "image_id": 1, "category_id": 4, "bbox": [2, 2, 3, 3]},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.json"
            output = Path(directory) / "converted.json"
            source.write_text(json.dumps(raw))
            report = converter.convert_split(source, output)
            result = json.loads(output.read_text())
        self.assertEqual(report["dropped_dontcare"], 1)
        self.assertEqual(result["images"][0]["file_name"], "example.jpg")
        self.assertEqual(len(result["annotations"]), 1)
        self.assertEqual(result["annotations"][0]["iscrowd"], 0)
        self.assertEqual(len(result["categories"]), 4)

    def test_config_paths_do_not_depend_on_working_directory(self):
        loader = load_module("release_config", "tools/release_config.py")
        absolute = str(ROOT / "custom-test.json")

        class FakeConfig:
            def __init__(self, path, **overrides):
                self.yaml_cfg = {
                    "train_dataloader": {"dataset": {
                        "img_folder": "dataset/HIT-UAV/images_train",
                        "ann_file": "dataset/HIT-UAV/annotations/instances_train.json",
                    }},
                    "val_dataloader": {"dataset": {"ann_file": absolute}},
                }

        core = types.ModuleType("engine.core")
        core.YAMLConfig = FakeConfig
        with patch.dict(sys.modules, {"engine": types.ModuleType("engine"), "engine.core": core}):
            config = loader.load_config("unused.yml")
        train = config.yaml_cfg["train_dataloader"]["dataset"]
        self.assertEqual(train["img_folder"], str(ROOT / "dataset/HIT-UAV/images_train"))
        self.assertEqual(config.yaml_cfg["val_dataloader"]["dataset"]["ann_file"], absolute)


if __name__ == "__main__":
    unittest.main()
