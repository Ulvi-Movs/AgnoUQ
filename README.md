# AgnoUQ: Agnostic Uncertainty Quantification - Reproducibility Repository

This repository contains the essential code for reproducing the benchmarking and transferability experiments from our paper on **AgnoUQ** (Agnostic Uncertainty Quantification).

## Overview

**AgnoUQ** is a Random Forest-based uncertainty quantification method that learns to predict epistemic uncertainty from perturbation-response features, without requiring access to model gradients or internal parameters.

### Key Features

- **Gradient-free**: Works with white-box models
- **Transferable**: RF trained on one architecture generalizes to others
- **Competitive**: Matches or exceeds gradient-based methods on OOD detection
- **Efficient**: Fast inference after one-time RF training

## Repository Structure

```
reproducibility/
├── benchmarks/              # OOD detection benchmarking
│   ├── configurable_ood_experiment.py
│   └── README.md
├── transferability/         # Cross-architecture transfer experiments
│   ├── full_cross_architecture_rf_transfer.py
│   ├── agnouq_training.py
│   └── README.md
├── models/                  # Neural network architectures
│   ├── resnet_cifar.py
│   └── resnet_cifar100.py
├── data/                    # Dataset loaders
│   └── dataloaders.py
├── methods/                 # Uncertainty quantification methods
│   ├── gradient_methods.py
│   ├── perturbation_methods.py
│   ├── entropy_methods.py
│   ├── bayesian_methods.py
│   └── regrad_enhanced.py
├── utils/                   # Utility functions
│   ├── feature_extraction.py
│   └── augmentations.py
├── scripts/                 # Helper scripts
│   ├── download_models.sh
│   └── run_all_benchmarks.sh
└── configs/                 # Configuration files
    └── datasets.yaml
```

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone [[repository-url](https://github.com/Ulvi-Movs/AgnoUQ)]
cd AgnoUQ

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Pre-trained Models

```bash
# Download pre-trained neural network checkpoints
bash scripts/download_models.sh
```

This will download:
- ResNet-18 trained on CIFAR-10
- ResNet-56 trained on CIFAR-100
- ResNet-18 trained on SVHN
- ResNet-18 trained on LSUN
- ResNet-18 pretrained on Places365

### 3. Run Benchmarking Experiments

**Example 1: CIFAR-10 (ID) vs SVHN (OOD)**

```bash
cd benchmarks
python configurable_ood_experiment.py --id_dataset cifar10 --ood_dataset svhn --num_runs 3
```

**Example 2: CIFAR-100 (ID) vs LSUN (OOD)**

```bash
python configurable_ood_experiment.py --id_dataset cifar100 --ood_dataset lsun --num_runs 3
```

This will evaluate 13 methods including:
- 12 baseline methods (NEGrad, UNGrad, GradNorm, ExGrad, etc.)
- **AgnoUQ** (our method)

### 4. Run Transferability Experiments

```bash
cd transferability
python full_cross_architecture_rf_transfer.py --n_train 300 --n_test 200
```

This demonstrates that AgnoUQ trained on one architecture (e.g., CNN) transfers to other architectures (e.g., ResNet, ViT).

## Detailed Usage

### Benchmarking: OOD Detection

The `configurable_ood_experiment.py` script evaluates multiple uncertainty methods on OOD detection tasks.

**Arguments:**
- `--id_dataset`: In-distribution dataset (cifar10, cifar100, svhn)
- `--ood_dataset`: Out-of-distribution dataset (cifar10, cifar100, svhn, lsun)
- `--num_runs`: Number of independent runs (default: 3)
- `--max_samples`: Samples per dataset per run (default: 200)
- `--device`: Device to use (cuda/mps/cpu, auto-detect if not specified)

**Output:**
- AUROC (%) for each method
- AUPR (%) for each method
- Execution time (ms/sample)
- Results saved to `results/` directory

**Example output:**
```
Method               AUROC (%)              AUPR (%)               Execution Time (ms)
------------------------------------------------------------------------------------------
NEGrad              85.23 ± 1.45           83.12 ± 1.67           12.34 ± 0.56
UNGrad              84.56 ± 1.32           82.45 ± 1.54           11.89 ± 0.48
...
AgnoUQ              87.45 ± 1.12           85.67 ± 1.23           8.45 ± 0.34
```

### Transferability: Cross-Architecture Transfer

The `full_cross_architecture_rf_transfer.py` script demonstrates that AgnoUQ trained on one architecture generalizes to others.

**Arguments:**
- `--n_train`: Number of training samples per architecture (default: 300)
- `--n_test`: Number of test samples per architecture (default: 200)
- `--device`: Device to use (cuda/mps/cpu)

**Output:**
- Transfer matrix showing R² scores
- Correlation plots
- Feature importance analysis

### Training AgnoUQ from Scratch

If you want to train AgnoUQ on your own data:

```bash
cd transferability
python agnouq_training.py --id_dataset cifar10 --ood_dataset svhn
```

This will:
1. Generate augmented training dataset (clean ID vs augmented OOD)
2. Extract perturbation-response features (30 features)
3. Train Random Forest with grid search
4. Save trained model to `models/agnouq_cifar10_svhn.pkl`

## Datasets

The following datasets are supported:

- **CIFAR-10**: 10 classes, 32×32 color images (auto-download)
- **CIFAR-100**: 100 classes, 32×32 color images (auto-download)
- **SVHN**: Street View House Numbers, 32×32 color images (auto-download)
- **LSUN**: Large-scale Scene Understanding, 10 scene classes (requires manual download)
- **Places365**: 365 scene categories, pretrained model available

### Manual Dataset Setup (LSUN)

LSUN must be downloaded manually:

```bash
# Download LSUN-resize dataset
mkdir -p data/LSUN
cd data/LSUN
# Follow instructions at: https://github.com/fyu/lsun
```

## Configuration

Edit `configs/datasets.yaml` to customize:
- Dataset paths
- Model checkpoints
- Hyperparameters

## Results

All experimental results are saved to the `results/` directory with timestamps:

```
results/
├── cifar10_svhn_results.json
├── cifar100_lsun_results.json
└── transfer_matrix_20260604.json
```

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@inproceedings{agnouq2026,
  title={AgnoUQ: Agnostic Uncertainty Quantification via Perturbation-Response Features},
  author={[Ulvi Movsum-zada, Szymon Jasiński, Kajetan Ożóg ]},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Requirements

- Python 3.8+
- PyTorch 2.0+
- scikit-learn 1.0+
- See `requirements.txt` for full list

## Troubleshooting

### CUDA Out of Memory

If you encounter CUDA OOM errors, reduce batch size or use CPU:

```bash
python configurable_ood_experiment.py --device cpu --max_samples 100
```

### Missing Datasets

Datasets are automatically downloaded on first run. If download fails, check your internet connection and try again.

### Model Checkpoints Not Found

Run `bash scripts/download_models.sh` to download pre-trained models.

## Contact

For questions or issues, please open an issue on GitHub or contact [ulvi.movsumzade@gmail.com].
