# Reproduce the experiments

Run these commands from the repository root on Linux with an NVIDIA GPU. The study used Python 3.11.9, PyTorch 2.9.1 and torchvision 0.24.1 with CUDA 12.8, and one V100 32 GB per run. Choose a PyTorch build for your CUDA environment. The full campaign runs two jobs in parallel.

## Prepare the environment and data

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
python -m unittest discover -s tests -q
bash tools/bootstrap.sh
```

Bootstrap checks out [RT-DETRv4](https://github.com/RT-DETRs/RT-DETRv4/tree/55fefaa) and [HIT-UAV](https://github.com/suojiashun/hit-uav-infrared-thermal-dataset/tree/6692596), downloads the official RT-DETRv4-S COCO checkpoint, and generates COCO-format annotations. The first training run may also download the ImageNet backbone weights. See the header of `tools/bootstrap.sh` for the offline weight location.

HIT-UAV's official train, validation, and test splits contain 2,029, 290, and 579 images. The released 10% subsets contain 203 training images each. The converter drops `DontCare` and retains Person, Car, Bicycle, and OtherVehicle. All training runs disable foundation-model distillation.

## Train

Run a one-epoch smoke test.

```bash
python -m torch.distributed.run --nproc_per_node=1 --master_port=29510 \
  tools/run_pilot_train.py --strategy heads --budget 10 --seed 0 --smoke-test
```

Smoke-test files are written under `runs/smoke/`. The full experiment uses 72 epochs, a training batch of 32, a validation batch of 16, and validation AP to choose the checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run \
  --nproc_per_node=1 --master_port=29510 tools/run_pilot_train.py \
  --strategy full --budget 10 --seed 0
```

For the 11-run campaign on two GPUs, run `bash tools/run_campaign.sh`. On one GPU, repeat the single-run command for `heads`, `decoder_heads`, and `full` at 10% with seeds 0–2, then for `heads` and `full` at 100% with seed 0.

## Evaluate and summarize

```bash
python -m torch.distributed.run --nproc_per_node=1 --master_port=29540 \
  tools/eval_test.py --strategy full --budget 10 --seed 0
```

`bash tools/run_test_evals.sh` evaluates all runs on GPU 0. `bash tools/run_per_class_test.sh` produces the per-class tables. Evaluation uses `best_stg2.pth` when present, with `best_stg1.pth` as the fallback. Aggregate test evaluation appends a row each time it runs.

Collect and plot your run results.

```bash
python experiment_tools/collect_results.py
python experiment_tools/collect_val_curves.py
python experiment_tools/make_figures.py --tables-dir outputs/tables
python experiment_tools/plot_val_curves.py --tables-dir outputs/tables
```

Generated tables and plots go into `outputs/`. The reference files in `artifacts/` and `splits/` can be verified with `sha256sum -c SHA256SUMS` from the repository root.

## Measure training memory

The separate three-epoch profiles in the paper measure peak CUDA allocated memory. The campaign results also record peak CUDA reserved memory. Rerun one controlled profile as follows.

```bash
python -m torch.distributed.run --nproc_per_node=1 --master_port=29550 \
  tools/profile_memory.py --strategy decoder_heads --budget 10 --seed 0
python experiment_tools/report_memory_audit.py --profiles-dir outputs/memory_profile
```

Use `heads` and `full` for the other profiles. Running the report command without `--profiles-dir` reads the saved profiles.
