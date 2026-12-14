# DSCI-619_Fall-2026
# intel-scenes-customization-final

Custom PyTorch components, controlled ablations, and TorchScript deployment benchmarks on the **Intel Image Classification** dataset (`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`).

## Submission Details
- **Repository:** `intel-scenes-customization-final`
- **Tag / Release:** `v1.0-submission`
- **Pinned Commit Hash:** `<commit-hash-after-push>` (run `git rev-parse HEAD` after committing and update before tagging `v1.0-submission`)
- **Instructor Access (if private):** Add instructor GitHub account(s) as Collaborators (`Read`) and list usernames here.
- **Project Report:** [report.md](report.md)
- **Notebook:** [notebooks/intel_scenes_final.ipynb](notebooks/intel_scenes_final.ipynb)

## Project Structure
```text
intel-scenes-customization-final/
├── .gitignore
├── requirements.txt
├── README.md
├── report.md
├── notebooks/
│   └── intel_scenes_final.ipynb
├── src/
│   ├── __init__.py
│   ├── utils.py                   # Seed setup, device selection, parameter/size helpers
│   ├── custom_components.py       # Swish, HardSwishFn/HardSwish, ResidualConv, SE, Losses, Meters
│   ├── data.py                    # Stratified split, 224x224 transforms, DataBundle & DataLoaders
│   ├── models.py                  # BaselineCNN, MobileNetV3-Small transfer, CustomNet
│   ├── engine.py                  # Training loop, TensorBoard logs, latency bench, TorchScript export
│   ├── visualize.py               # Training curves, confusion matrices, ablation & error plots
│   └── run_experiments.py         # CLI entrypoint for full benchmark and ablations
├── tests/
│   ├── test_components.py         # Gradcheck, dtype/shape, loss stability, metric tests
│   └── bench_cpu.py               # DataLoader worker and CPU step timing benchmark
├── data/                          # (gitignored) seg_train/, seg_test/, seg_pred/
├── checkpoints/                   # (gitignored) best_overall_torchscript.pt, best_custom_torchscript.pt, *.pth
├── logs/                          # (gitignored) CSV histories, ablation_summary.csv, tensorboard/
└── plots/                         # Saved PNG figures
```

## Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Dataset Layout
Download the [Intel Image Classification dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification/data) and extract into `data/` (`seg_pred/` is ignored):
```text
data/
├── seg_train/<class>/*.jpg   # 14,034 images (split 90/10 stratified into 12,630 train / 1,404 val)
├── seg_test/<class>/*.jpg    # 3,000 test images
└── seg_pred/*.jpg            # unlabeled (ignored)
```

## One-Line Run Commands
Run unit tests (`HardSwishFn` double-precision `gradcheck`, layer/loss/meter checks):
```bash
python tests/test_components.py
```

Run all baselines, transfer learning runs, and the three controlled ablations:
```bash
python -u src/run_experiments.py --epochs-scratch 6 --epochs-transfer-frozen 5 --epochs-transfer-finetune 4 --seed 42
```

Run a subset of configurations:
```bash
python -u src/run_experiments.py --only Custom_HardSwish_ResSE_CE Custom_HardSwish_ResSE_LS01
```

View TensorBoard logs:
```bash
tensorboard --logdir logs/tensorboard
```

## Results & Ablation Tables

### Full Benchmark (Sorted by Test Macro-F1)
| Run | Group | Params | Size (MB) | Val Top-1 (%) | Test Top-1 (%) | Test Top-5 (%) | Test Macro-F1 | Latency bs=1 (ms) | Throughput (img/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Transfer_MobileNetV3_FineTune` | Transfer | 1,524,006 | 5.86 | 94.30 | **93.60** | 99.97 | **0.9372** | 17.18 | 151.3 |
| `Transfer_MobileNetV3_Frozen` | Transfer | 1,524,006 | 5.86 | 91.74 | 90.17 | 100.00 | 0.9048 | 11.07 | 154.3 |
| `Custom_HardSwish_ResSE_LS01` | 2_Loss | 97,702 | **0.38** | 85.61 | **85.93** | 99.80 | **0.8609** | 5.15 | 271.9 |
| `Custom_Swish_ResSE_CE` | 1_Activation | 97,712 | 0.38 | 86.82 | 85.53 | 99.77 | 0.8570 | 4.11 | 262.6 |
| `Custom_HardSwish_ResSE_CE` | Anchor | 97,702 | 0.38 | 85.54 | 85.40 | 99.80 | 0.8552 | 4.86 | 276.0 |
| `Custom_HardSwish_ResSE_Focal2` | 2_Loss | 97,702 | 0.38 | 84.83 | 85.33 | 99.83 | 0.8548 | 6.78 | 265.2 |
| `Custom_ReLU_ResSE_CE` | 1_Activation | 97,702 | 0.38 | 85.90 | 85.03 | 99.87 | 0.8510 | 3.93 | 305.0 |
| `BaselineCNN_Aug` | Baseline_Aug | 164,446 | 0.63 | 83.76 | 84.23 | 99.83 | 0.8444 | 2.54 | 287.1 |
| `BaselineCNN_NoAug` | Baseline | 164,446 | 0.63 | 84.69 | 84.10 | 99.83 | 0.8432 | 3.01 | 254.1 |
| `Custom_HardSwish_NoResSE_CE` | 3_Layer | 96,086 | 0.37 | 84.26 | 83.97 | 99.83 | 0.8408 | 3.90 | 287.7 |

### Controlled Ablations (`CustomNet`, Seed=42, AdamW lr=3e-3)
- **Activation:** `ReLU` (85.03%, F1=0.8510) < `HardSwish` (85.40%, F1=0.8552) < `Swish` (85.53%, F1=0.8570)
- **Loss:** `Focal(gamma=2)` (85.33%, F1=0.8548) < `CE` (85.40%, F1=0.8552) < `LabelSmoothing(eps=0.1)` (**85.93%**, F1=**0.8609**)
- **Layer:** Plain Conv without skip/SE (`96,086` params: 83.97%, F1=0.8408) < `ResidualConv + SqueezeExcite2d` (`97,702` params: **85.40%**, F1=**0.8552**)

## Artifact Locations
- **Plots (`plots/`):** `training_curves_main.png`, `training_curves_ablations.png`, `ablation_comparison.png`, `deployment_tradeoff.png`, `confusion_matrix_best_overall.png`, `confusion_matrix_best_custom.png`, `error_analysis_best_overall.png`
- **Checkpoints (`checkpoints/`, gitignored):** `best_overall_torchscript.pt`, `best_overall_weights.pth`, `best_custom_torchscript.pt`, `best_custom_weights.pth`, and `<RunName>_best.pth`
- **Logs (`logs/`, gitignored):** `ablation_summary.csv`, `split_counts.csv`, `per_class_metrics_best_overall.csv`, `test_misclassifications_best_overall.csv`, per-run `<RunName>.csv`, and `tensorboard/<RunName>/`
