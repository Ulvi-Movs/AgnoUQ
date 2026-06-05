# AgnoUQ Benchmarking

This directory contains scripts for benchmarking uncertainty quantification methods on OOD detection tasks.

## Quick Start

### 1. Download Models

First, download the pre-trained models:

```bash
cd ..
bash scripts/download_models.sh
cd benchmarks
```

### 2. Run Benchmark

**Example: CIFAR-10 (ID) vs SVHN (OOD)**

```bash
python configurable_ood_experiment_simplified.py --id_dataset cifar10 --ood_dataset svhn --num_runs 3
```

**Example: CIFAR-100 (ID) vs LSUN (OOD)**

```bash
python configurable_ood_experiment_simplified.py --id_dataset cifar100 --ood_dataset lsun --num_runs 3
```

## Available Datasets

- **cifar10**: CIFAR-10 (10 classes, 32×32 images)
- **cifar100**: CIFAR-100 (100 classes, 32×32 images)
- **svhn**: Street View House Numbers (10 classes, 32×32 images)
- **lsun**: LSUN-resize (scene understanding, 32×32 images) - requires manual download

## Methods Evaluated

The benchmark evaluates 12 baseline methods:

1. **NEGrad**: Negative gradient norm
2. **UNGrad**: Unnormalized gradient
3. **GradNorm**: Gradient norm
4. **ExGrad**: Expected gradient
5. **Perturb x**: Input perturbation
6. **Perturb θ**: Parameter perturbation
7. **MC-AA**: Monte Carlo adversarial augmentation
8. **Inserted Dropout**: Dropout-based uncertainty
9. **Entropy**: Predictive entropy
10. **ExGrad V Term**: Expected gradient variance term
11. **LA**: Laplace Approximation
12. **REGrad***: Enhanced REGrad (paper's method)

## Output

Results are saved to `results/` directory with the following metrics:

- **AUROC (%)**: Area Under ROC Curve
- **AUPR (%)**: Area Under Precision-Recall Curve
- **Time (ms/sample)**: Execution time per sample

Example output:

```
Method               AUROC (%)              AUPR (%)               Execution Time (ms)
------------------------------------------------------------------------------------------
NEGrad              85.23 ± 1.45           83.12 ± 1.67           12.34 ± 0.56
UNGrad              84.56 ± 1.32           82.45 ± 1.54           11.89 ± 0.48
...
REGrad*             87.45 ± 1.12           85.67 ± 1.23           15.23 ± 0.67
```

## Command-Line Arguments

```
--id_dataset      In-distribution dataset (cifar10, cifar100, svhn)
--ood_dataset     Out-of-distribution dataset (cifar10, cifar100, svhn, lsun)
--num_runs        Number of independent runs (default: 3)
--max_samples     Samples per dataset per run (default: 200)
--device          Device to use (cuda/mps/cpu, auto-detect if not specified)
--output_dir      Output directory for results (default: results)
```

## Notes

- Datasets are automatically downloaded on first run (except LSUN)
- Results are averaged over multiple runs with different random seeds
- GPU/MPS acceleration is automatically used if available