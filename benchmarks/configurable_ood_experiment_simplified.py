"""
AgnoUQ Benchmarking: Simplified OOD Detection Experiment

This script evaluates multiple uncertainty quantification methods on OOD detection tasks,
including AgnoUQ (our Random Forest-based method).

Usage:
    python configurable_ood_experiment_simplified.py --id_dataset cifar10 --ood_dataset svhn
"""

import sys
import os
from pathlib import Path
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm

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
from models.resnet_svhn import ResNetSVHN
from models.resnet_lsun import ResNetLSUN
from models.resnet_places365 import ResNetPlaces365, load_places365_model


# ============================================================================
# CONFIGURATION
# ============================================================================

DATASET_CONFIGS = {
    'cifar10': {
        'name': 'CIFAR-10',
        'loader_fn': get_cifar10_loaders,
        'num_classes': 10,
        'model_class': ResNetCIFAR,
        'model_path': 'models/resnet18_cifar10_best.pth'
    },
    'cifar100': {
        'name': 'CIFAR-100',
        'loader_fn': get_cifar100_loaders,
        'num_classes': 100,
        'model_class': ResNet56_CIFAR100,
        'model_path': 'models/resnet56_cifar100_best.pth'
    },
    'svhn': {
        'name': 'SVHN',
        'loader_fn': get_svhn_loaders,
        'num_classes': 10,
        'model_class': ResNetSVHN,
        'model_path': 'models/resnet18_svhn_best.pth'
    },
    'lsun': {
        'name': 'LSUN-resize',
        'loader_fn': get_lsun_resize_loaders,
        'num_classes': 10,
        'model_class': ResNetLSUN,
        'model_path': 'models/resnet18_lsun_best.pth'
    },
    'places365': {
        'name': 'Places365',
        'loader_fn': None,  # Uses special loader
        'num_classes': 365,
        'model_class': ResNetPlaces365,
        'model_path': 'models/resnet18_places365.pth'
    }
}


# ============================================================================
# DEVICE SELECTION
# ============================================================================

def get_device(device_arg=None):
    """Get the best available device for computation."""
    if device_arg:
        if device_arg == 'cuda' and torch.cuda.is_available():
            return torch.device('cuda')
        elif device_arg == 'mps' and torch.backends.mps.is_available():
            return torch.device('mps')
        elif device_arg == 'cpu':
            return torch.device('cpu')
        else:
            print(f"⚠ Device '{device_arg}' not available. Using auto-detection.")
    
    # Auto-detect
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model(config, device):
    """Load pre-trained model"""
    model_path = Path(__file__).parent.parent / config['model_path']
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    
    # Special handling for Places365
    if config['model_class'] == ResNetPlaces365:
        model = load_places365_model(pretrained_path=str(model_path), device=str(device))
        return model
    
    # Create model instance
    if config['num_classes'] == 10:
        model = config['model_class']()
    else:
        model = config['model_class'](num_classes=config['num_classes'])
    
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
        if len(all_images) * images.size(0) >= max_samples * 2:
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
        img = img.unsqueeze(0).to(device)
        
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
            }
        }
    
    return aggregated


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
    parser = argparse.ArgumentParser(description='AgnoUQ OOD Detection Benchmark')
    parser.add_argument('--id_dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar100', 'svhn', 'lsun', 'places365'],
                        help='In-distribution dataset')
    parser.add_argument('--ood_dataset', type=str, default='svhn',
                        choices=['cifar10', 'cifar100', 'svhn', 'lsun'],
                        help='Out-of-distribution dataset')
    parser.add_argument('--num_runs', type=int, default=3,
                        help='Number of independent runs')
    parser.add_argument('--max_samples', type=int, default=200,
                        help='Number of samples per dataset per run')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Output directory for results')
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'mps', 'cpu', None],
                        help='Device to use (auto-detect if not specified)')
    
    args = parser.parse_args()
    
    # Validate configuration
    if args.id_dataset == args.ood_dataset:
        raise ValueError("ID and OOD datasets must be different!")
    
    # Setup device
    device = get_device(args.device)
    
    # Print configuration
    device_name = str(device)
    if device.type == 'cuda':
        device_name = f"CUDA ({torch.cuda.get_device_name(0)})"
    elif device.type == 'mps':
        device_name = "MPS (Apple Silicon GPU)"
    
    print(f"\n{'='*80}")
    print(f"AgnoUQ BENCHMARKING")
    print(f"{'='*80}")
    print(f"Device: {device_name}")
    print(f"ID Dataset: {DATASET_CONFIGS[args.id_dataset]['name']}")
    print(f"OOD Dataset: {DATASET_CONFIGS[args.ood_dataset]['name']}")
    print(f"Number of runs: {args.num_runs}")
    print(f"Samples per run: {args.max_samples}")
    print(f"{'='*80}\n")
    
    # Load model
    id_config = DATASET_CONFIGS[args.id_dataset]
    print(f"Loading model trained on {id_config['name']}...")
    model = load_model(id_config, device)
    
    # Load datasets
    print("Loading datasets...")
    id_train_loader, id_test_loader = id_config['loader_fn'](
        root='./data',
        batch_size=64,
        num_workers=0,
        download=True,
        augment=False
    )
    
    ood_config = DATASET_CONFIGS[args.ood_dataset]
    if args.ood_dataset == 'lsun':
        ood_train_loader, ood_test_loader = ood_config['loader_fn'](
            root='./data/LSUN',
            batch_size=64,
            num_workers=0
        )
    else:
        ood_train_loader, ood_test_loader = ood_config['loader_fn'](
            root='./data',
            batch_size=64,
            num_workers=0,
            download=True,
            augment=False
        )
    
    # Initialize methods
    print("Initializing uncertainty methods...")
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
    
    # Aggregate results
    final_results = aggregate_results(all_results)
    
    # Print results table
    print_results_table(final_results, id_config['name'], ood_config['name'])
    
    # Save results
    output_dir = Path(__file__).parent / args.output_dir
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / f"{args.id_dataset}_{args.ood_dataset}_results.json"
    
    results_with_metadata = {
        'metadata': {
            'id_dataset': args.id_dataset,
            'ood_dataset': args.ood_dataset,
            'id_dataset_name': id_config['name'],
            'ood_dataset_name': ood_config['name'],
            'num_runs': args.num_runs,
            'max_samples': args.max_samples,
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

