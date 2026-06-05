"""
AgnoUQ Benchmarking: Configurable OOD Detection Experiment

This script evaluates multiple uncertainty quantification methods on OOD detection tasks,
including AgnoUQ (our Random Forest-based method).

Configurable parameters:
- ID Dataset (dataset on which model was trained)
- OOD Dataset (out-of-distribution dataset for testing)
- Model architecture and checkpoint
- Number of runs and samples

Metrics computed:
- AUROC (Area Under ROC Curve) in %
- AUPR (Area Under Precision-Recall Curve) in %
- Execution Time in ms/sample

Usage:
    python configurable_ood_experiment.py --id_dataset cifar10 --ood_dataset svhn
"""

import sys
import os
from pathlib import Path
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm
import joblib

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import epistemic methods
from methods.gradient_methods import NEGrad, UNGrad, GradNorm, ExGrad
from methods.perturbation_methods import PerturbX, PerturbTheta, MCAA, InsertedDropout
from methods.entropy_methods import Entropy, ExGradVTerm
from methods.bayesian_methods import LaplaceApproximation
from methods.regrad_enhanced import REGradEnhanced

# Import dataloaders
from data.dataloaders import get_cifar10_loaders, get_svhn_loaders, get_cifar100_loaders, get_lsun_resize_loaders

# Import models
from models.resnet_cifar import ResNetCIFAR
from models.resnet_cifar100 import ResNet56_CIFAR100


# ============================================================================
# CONFIGURATION
# ============================================================================

DATASET_CONFIGS = {
    'cifar10': {
        'name': 'CIFAR-10',
        'loader_fn': get_cifar10_loaders,
        'num_classes': 10,
        'model_type': 'resnet18',
        'model_path': 'models/resnet18_cifar10_best.pth'
    },
    'cifar100': {
        'name': 'CIFAR-100',
        'loader_fn': get_cifar100_loaders,
        'num_classes': 100,
        'model_type': 'resnet56',
        'model_path': 'models/resnet56_cifar100_best.pth'
    },
    'svhn': {
        'name': 'SVHN',
        'loader_fn': get_svhn_loaders,
        'num_classes': 10,
        'model_type': 'resnet18',
        'model_path': 'models/resnet18_svhn_best.pth'
    },
    'lsun': {
        'name': 'LSUN-resize',
        'loader_fn': get_lsun_resize_loaders,
        'num_classes': 10,
        'model_type': 'resnet18',
        'model_path': 'models/resnet18_lsun_best.pth'
    }
}


# ============================================================================
# DEVICE SELECTION
# ============================================================================

def get_device(device_arg=None):
    """
    Get the best available device for computation.
    
    Priority:
    1. User-specified device (if provided)
    2. CUDA (NVIDIA GPU)
    3. MPS (Apple Silicon GPU)
    4. CPU (fallback)
    
    Args:
        device_arg: User-specified device ('cuda', 'mps', 'cpu', or None for auto)
        
    Returns:
        torch.device object
    """
    if device_arg:
        # User specified device
        if device_arg == 'cuda':
            if torch.cuda.is_available():
                return torch.device('cuda')
            else:
                print("⚠ CUDA requested but not available. Falling back to CPU.")
                return torch.device('cpu')
        elif device_arg == 'mps':
            if torch.backends.mps.is_available():
                return torch.device('mps')
            else:
                print("⚠ MPS requested but not available. Falling back to CPU.")
                return torch.device('cpu')
        elif device_arg == 'cpu':
            return torch.device('cpu')
        else:
            print(f"⚠ Unknown device '{device_arg}'. Using auto-detection.")
    
    # Auto-detect best available device
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model(model_path, model_type, num_classes, device):
    """Load pre-trained model"""
    if model_type == 'resnet18':
        model = ResNetCIFAR(num_classes=num_classes)
    elif model_type == 'resnet56':
        model = ResNet56_CIFAR100(num_classes=num_classes)
    elif model_type == 'resnet152':
        model = ResNet56_CIFAR100(num_classes=num_classes)  # Using ResNet56 for CIFAR-100
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model


# ============================================================================
# DATA COLLECTION
# ============================================================================

def collect_samples(loader, max_samples, seed):
    """Collect random subset of samples from dataloader"""
    np.random.seed(seed)
    
    all_images = []
    all_labels = []
    
    for images, labels in loader:
        all_images.append(images)
        all_labels.append(labels)
        if len(all_images) * images.size(0) >= max_samples * 2:  # Collect extra for sampling
            break
    
    all_images = torch.cat(all_images, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # Random sampling
    indices = np.random.choice(len(all_images), size=min(max_samples, len(all_images)), replace=False)
    return all_images[indices], all_labels[indices]


# ============================================================================
# UNCERTAINTY COMPUTATION
# ============================================================================

def compute_uncertainty_scores(method, model, images, device, desc="Processing"):
    """Compute uncertainty scores for images with timing"""
    uncertainties = []
    times = []
    
    for img in tqdm(images, desc=desc, unit="img", leave=False):
        img = img.unsqueeze(0).to(device)  # Add batch dimension
        
        start_time = time.time()
        uncertainty = method.compute_uncertainty_single(model, img)
        elapsed = time.time() - start_time
        
        uncertainties.append(uncertainty)
        times.append(elapsed)
    
    return np.array(uncertainties), np.mean(times) * 1000  # Convert to ms


# ============================================================================
# EXPERIMENT EXECUTION
# ============================================================================

def run_single_experiment(model, id_loader, ood_loader, methods, device, seed, max_samples=200):
    """Run experiment for a single seed"""
    print(f"\n{'='*80}")
    print(f"Running experiment with seed {seed}")
    print(f"{'='*80}")
    
    # Collect samples
    print(f"Collecting {max_samples} ID samples...")
    id_images, id_labels = collect_samples(id_loader, max_samples, seed)
    
    print(f"Collecting {max_samples} OOD samples...")
    ood_images, ood_labels = collect_samples(ood_loader, max_samples, seed + 1000)
    
    # Ground truth labels (0 = ID, 1 = OOD)
    y_true = np.concatenate([np.zeros(len(id_images)), np.ones(len(ood_images))])
    
    results = {}
    
    # Use tqdm for progress bar over methods
    method_items = list(methods.items())
    for method_name, method in tqdm(method_items, desc="Methods", unit="method"):
        print(f"\n{'='*60}")
        print(f"Processing {method_name}")
        print(f"{'='*60}")
        
        # Compute uncertainties for ID samples
        id_uncertainties, id_time = compute_uncertainty_scores(
            method, model, id_images, device, desc="ID samples"
        )
        
        # Compute uncertainties for OOD samples
        ood_uncertainties, ood_time = compute_uncertainty_scores(
            method, model, ood_images, device, desc="OOD samples"
        )
        
        # Combine uncertainties
        y_scores = np.concatenate([id_uncertainties, ood_uncertainties])
        
        # Compute metrics
        auroc = roc_auc_score(y_true, y_scores) * 100
        aupr = average_precision_score(y_true, y_scores) * 100
        avg_time = (id_time + ood_time) / 2
        
        results[method_name] = {
            'auroc': auroc,
            'aupr': aupr,
            'time_ms': avg_time
        }
        
        print(f"\n✓ Results for {method_name}:")
        print(f"  AUROC: {auroc:.2f}%")
        print(f"  AUPR: {aupr:.2f}%")
        print(f"  Execution Time: {avg_time:.2f} ms/sample")
    
    return results


def aggregate_results(all_results):
    """Aggregate results across multiple runs"""
    methods = list(all_results[0].keys())
    aggregated = {}
    
    for method in methods:
        aurocs = [run[method]['auroc'] for run in all_results]
        auprs = [run[method]['aupr'] for run in all_results]
        times = [run[method]['time_ms'] for run in all_results]
        
        aggregated[method] = {
            'auroc': {
                'mean': np.mean(aurocs),
                'std': np.std(aurocs)
            },
            'aupr': {
                'mean': np.mean(auprs),
                'std': np.std(auprs)
            },
            'time_ms': {
                'mean': np.mean(times),
                'std': np.std(times)
            },
            'per_run': [
                {'auroc': aurocs[i], 'aupr': auprs[i], 'time_ms': times[i]}
                for i in range(len(aurocs))
            ]
        }
    
    return aggregated


# ============================================================================
# AGNOUQ INTEGRATION
# ============================================================================

def run_agno_uq(model, id_dataset, ood_dataset, device, seeds, max_samples):
    """
    Run AgnoUQ (Random Forest OOD detection with basic features only)
    
    This wrapper integrates rf_ood_experiment.py functionality with the same
    random seeds as other methods for fair comparison.
    
    Args:
        model: Pre-trained neural network
        id_dataset: ID dataset name
        ood_dataset: OOD dataset name
        device: torch device
        seeds: List of random seeds (same as other methods)
        max_samples: Number of samples per run
    
    Returns:
        Dictionary with aggregated results in configurable_ood_experiment format
    """
    print(f"\n{'='*80}")
    print("AgnoUQ: Random Forest with Basic Features (30 features, no perturbations)")
    print(f"{'='*80}")
    
    # Import RF functions
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from rf_ood_experiment import (
        get_cache_paths,
        generate_augmented_dataset,
        train_rf_with_gridsearch,
        run_ood_evaluation,
        BASIC_FEATURES,
        AUGMENTATION_CONFIG
    )
    
    # Get cache paths (basic features only, no perturbations)
    rf_paths = get_cache_paths(id_dataset, ood_dataset, use_perturbations=False)
    
    # Load or train RF model
    if rf_paths['dataset'].exists() and rf_paths['model'].exists():
        print("✓ Loading cached RF model and dataset...")
        rf_model = joblib.load(rf_paths['model'])
        print(f"  Model: {rf_paths['model']}")
    else:
        print("✗ No cached RF model found. Training new model...")
        print("  This may take 10-30 minutes depending on dataset size...")
        print(f"  Training strategy: {AUGMENTATION_CONFIG['num_id']} clean ID samples vs")
        print(f"                     {AUGMENTATION_CONFIG['num_ood_per_type'] * len(AUGMENTATION_CONFIG['augmentation_types'])} augmented OOD samples")
        
        # Generate augmented dataset
        df, metadata = generate_augmented_dataset(
            model, id_dataset, device, AUGMENTATION_CONFIG,
            use_perturbations=False  # Basic features only (30 features)
        )
        
        # Train RF with grid search
        rf_model, best_params = train_rf_with_gridsearch(df, BASIC_FEATURES)
        
        # Cache model and dataset
        rf_paths['training_dir'].mkdir(parents=True, exist_ok=True)
        joblib.dump(rf_model, rf_paths['model'])
        df.to_csv(rf_paths['dataset'], index=False)
        print(f"\n✓ Saved RF model to: {rf_paths['model']}")
        print(f"✓ Saved dataset to: {rf_paths['dataset']}")
    
    # Run RF evaluation with SAME SEEDS as other methods
    print(f"\nRunning evaluation with seeds: {seeds}")
    rf_results = run_ood_evaluation(
        rf_model, model, id_dataset, ood_dataset, device,
        num_runs=len(seeds),
        feature_list=BASIC_FEATURES,
        use_perturbations=False,
        seeds=seeds  # Pass same seeds as other methods!
    )
    
    # Convert to configurable_ood_experiment format
    agno_uq_results = {
        'auroc': rf_results['RF']['metrics']['auroc'],
        'aupr': rf_results['RF']['metrics']['aupr'],
        'time_ms': rf_results['RF']['metrics']['time_ms'],
        'per_run': rf_results['RF']['individual_runs']
    }
    
    print(f"\n✓ AgnoUQ Results:")
    print(f"  AUROC: {agno_uq_results['auroc']['mean']:.2f} ± {agno_uq_results['auroc']['std']:.2f}%")
    print(f"  AUPR:  {agno_uq_results['aupr']['mean']:.2f} ± {agno_uq_results['aupr']['std']:.2f}%")
    print(f"  Time:  {agno_uq_results['time_ms']['mean']:.2f} ± {agno_uq_results['time_ms']['std']:.2f} ms/sample")
    
    return agno_uq_results


# ============================================================================
# RESULTS DISPLAY
# ============================================================================

def print_results_table(results, id_name, ood_name):
    """Print results in a formatted table"""
    print(f"\n{'='*110}")
    print(f"FINAL RESULTS: {id_name} → {ood_name}")
    print(f"{'='*110}")
    print(f"{'Method':<20} {'AUROC (%)':<25} {'AUPR (%)':<25} {'Execution Time (ms)':<25}")
    print(f"{'-'*110}")
    
    for method, metrics in results.items():
        auroc_str = f"{metrics['auroc']['mean']:.2f} ± {metrics['auroc']['std']:.2f}"
        aupr_str = f"{metrics['aupr']['mean']:.2f} ± {metrics['aupr']['std']:.2f}"
        time_str = f"{metrics['time_ms']['mean']:.2f} ± {metrics['time_ms']['std']:.2f}"
        print(f"{method:<20} {auroc_str:<25} {aupr_str:<25} {time_str:<25}")
    
    print(f"{'='*110}\n")


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Configurable OOD Detection Experiment')
    parser.add_argument('--id_dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar100', 'svhn', 'lsun', 'places365'],
                        help='In-distribution dataset (model trained on this)')
    parser.add_argument('--ood_dataset', type=str, default='svhn',
                        choices=['cifar10', 'cifar100', 'svhn', 'lsun'],
                        help='Out-of-distribution dataset (for testing)')
    parser.add_argument('--num_runs', type=int, default=3,
                        help='Number of independent runs')
    parser.add_argument('--max_samples', type=int, default=200,
                        help='Number of samples per dataset per run')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Output directory for results')
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'mps', 'cpu', None],
                        help='Device to use (cuda/mps/cpu). Auto-detect if not specified.')
    
    args = parser.parse_args()
    
    # Validate configuration
    if args.id_dataset == args.ood_dataset:
        raise ValueError("ID and OOD datasets must be different!")
    
    # Setup device with MPS support
    device = get_device(args.device)
    
    # Print device info
    device_name = str(device)
    if device.type == 'cuda':
        device_name = f"CUDA ({torch.cuda.get_device_name(0)})"
    elif device.type == 'mps':
        device_name = "MPS (Apple Silicon GPU)"
    elif device.type == 'cpu':
        device_name = "CPU"
    
    print(f"\n{'='*80}")
    print(f"CONFIGURATION")
    print(f"{'='*80}")
    print(f"Device: {device_name}")
    print(f"ID Dataset: {DATASET_CONFIGS[args.id_dataset]['name']}")
    print(f"OOD Dataset: {DATASET_CONFIGS[args.ood_dataset]['name']}")
    print(f"Number of runs: {args.num_runs}")
    print(f"Samples per run: {args.max_samples}")
    print(f"{'='*80}\n")
    
    # Load model
    id_config = DATASET_CONFIGS[args.id_dataset]
    model_path = project_root / id_config['model_path']
    
    print(f"Loading {id_config['model_type']} model trained on {id_config['name']}...")
    model = load_model(model_path, id_config['model_type'], id_config['num_classes'], device)
    
    # Load datasets
    print("Loading datasets...")
    
    # Load ID dataset (handle special cases)
    if args.id_dataset == 'places365':
        # Places365 uses pretrained model, but we need ID test data
        # Use Places205 validation set as ID test set (real Places365 images)
        print("  Places365: Using Places205 validation set as ID test set")
        id_train_loader, id_test_loader = get_places205_loaders(
            root=str(project_root / "data" / "Places205"),
            batch_size=64,
            num_workers=0
        )
    elif args.id_dataset == 'lsun':
        id_train_loader, id_test_loader = id_config['loader_fn'](
            root=str(project_root / "data" / "LSUN"),
            batch_size=64,
            num_workers=0
        )
    else:
        id_train_loader, id_test_loader = id_config['loader_fn'](
            root=str(project_root / "data"),
            batch_size=64,
            num_workers=0,
            download=True,
            augment=False
        )
    
    # Load OOD dataset (handle LSUN separately)
    ood_config = DATASET_CONFIGS[args.ood_dataset]
    if args.ood_dataset == 'lsun':
        ood_train_loader, ood_test_loader = ood_config['loader_fn'](
            root=str(project_root / "data" / "LSUN"),
            batch_size=64,
            num_workers=0
        )
    else:
        ood_train_loader, ood_test_loader = ood_config['loader_fn'](
            root=str(project_root / "data"),
            batch_size=64,
            num_workers=0,
            download=True,
            augment=False
        )
    
    # Initialize methods
    print("Initializing epistemic uncertainty methods...")
    methods = {
        'NEGrad': NEGrad(),
        'UNGrad': UNGrad(),
        'GradNorm': GradNorm(),
        'ExGrad': ExGrad(),
        'Perturb x': PerturbX(num_samples=10, noise_std=0.01),
        'Perturb θ': PerturbTheta(num_samples=10, noise_std=0.01),
        'MC-AA': MCAA(num_samples=10, epsilon=0.01),
        'Inserted Dropout': InsertedDropout(num_samples=10, dropout_rate=0.1),
        'Entropy': Entropy(),
        'ExGrad V Term': ExGradVTerm(),
        'LA': LaplaceApproximation(num_samples=10),
        'REGrad*': REGradEnhanced(num_perturbations=3, noise_std=0.001, lambda_exp=0.5)
    }
    
    # Run experiments with different seeds
    seeds = [42, 123, 456][:args.num_runs]
    all_results = []
    
    for seed in seeds:
        results = run_single_experiment(
            model, id_test_loader, ood_test_loader, methods, device, seed,
            max_samples=args.max_samples
        )
        all_results.append(results)
    
    # Aggregate results from 12 methods
    final_results = aggregate_results(all_results)
    
    # Run AgnoUQ (RF with basic features) - uses SAME SEEDS
    agno_uq_results = run_agno_uq(
        model, args.id_dataset, args.ood_dataset, device,
        seeds, args.max_samples
    )
    
    # Add AgnoUQ to final results
    final_results['AgnoUQ'] = agno_uq_results
    
    # Print results table (now includes 13 methods)
    print_results_table(final_results, id_config['name'], ood_config['name'])
    
    # Save results
    output_dir = Path(__file__).parent / args.output_dir
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / f"{args.id_dataset}_{args.ood_dataset}_results.json"
    
    # Add metadata to results
    results_with_metadata = {
        'metadata': {
            'id_dataset': args.id_dataset,
            'ood_dataset': args.ood_dataset,
            'id_dataset_name': id_config['name'],
            'ood_dataset_name': ood_config['name'],
            'num_runs': args.num_runs,
            'max_samples': args.max_samples,
            'model_type': id_config['model_type'],
            'seeds': seeds
        },
        'results': final_results
    }
    
    with open(output_file, 'w') as f:
        json.dump(results_with_metadata, f, indent=2)
    
    print(f"✓ Results saved to: {output_file}")
    print(f"\nExperiment completed successfully!")


if __name__ == "__main__":
    main()