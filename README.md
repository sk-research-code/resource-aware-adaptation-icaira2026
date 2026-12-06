# Resource-aware fine-tuning of RT-DETRv4

Code and reference results for the paper ["Resource-Aware Adaptation of RT-DETRv4 Under Limited Annotations: Evidence from Thermal UAV Imagery"](https://ieeexplore.ieee.org/document/11769106), published at ICAIRA 2026.

Research code and reference results for adapting RT-DETRv4-S from COCO to HIT-UAV thermal imagery. The study compares heads-only, decoder-plus-heads, and full fine-tuning under limited annotations.

Release v1.0.0.

## Results

At the 10% annotation budget, decoder-plus-heads reached about 70% of full fine-tuning's test AP while updating 42.6% of the parameters and using about 36% of full fine-tuning’s peak CUDA allocated memory in an isolated three-epoch profile.

| Fine-tuning strategy | Trainable parameters | Mean test AP | Peak CUDA allocated memory |
| --- | ---: | ---: | ---: |
| Heads only | 6.2% | 0.0008 | 2.92 GB |
| Decoder + heads | 42.6% | 0.1430 | 6.17 GB |
| Full | 100% | 0.2045 | 17.34 GB |

Test AP is COCO AP@[.50:.95], averaged across three matched 10% subsets. With all training images, the single full-data runs reached 0.0841 AP for heads only and 0.5887 AP for full fine-tuning.

## Start here

Browse the saved [result tables](artifacts/tables), [validation plots](artifacts/figures), and [memory measurements](artifacts/memory_profile). The three released 10% training splits are in [splits/](splits/).

To render the validation plots from the saved CSVs, run these commands from the repository root with [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.11
uv pip install -r requirements-results.txt
uv run --no-project python experiment_tools/make_figures.py
uv run --no-project python experiment_tools/plot_val_curves.py
```

The plots are written to `outputs/figures/`. For data preparation, GPU training, and evaluation, see [REPRODUCE.md](REPRODUCE.md).

## License

The original research code is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details. Third-party software, model weights, and datasets remain subject to their respective terms.

## Citation

Sashank Kakaraparty, “Resource-Aware Adaptation of RT-DETRv4 Under Limited Annotations: Evidence from Thermal UAV Imagery,” *2026 International Conference on Artificial Intelligence Research and Application (ICAIRA)*, pp. 1260–1264. [IEEE Xplore](https://ieeexplore.ieee.org/document/11769106) · [DOI](https://doi.org/10.1109/ICAIRA72375.2026.11769106) · [CITATION.cff](CITATION.cff)
