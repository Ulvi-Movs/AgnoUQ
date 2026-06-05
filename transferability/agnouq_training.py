"""
Random Forest OOD Detection Experiment
Reproduces epistemic uncertainty experiments using Random Forest trained on perturbation-response features

Strategy:
1. Train RF on clean ID vs heavily augmented OOD (from same dataset)
   - ID: 500 clean images from CIFAR-10/100
   - OOD: 600 heavily augmented images (mixup, cutmix, fmix, puzzlemix, gaussian noise, salt-pepper noise)
2. Evaluate RF on real OOD datasets (SVHN, LSUN, etc.)
   - ID: 200 clean samples from CIFAR-10/100
   - OOD: 200 samples from different dataset

This script:
1. Loads pre-trained model (NO training)
2. Generates augmented training dataset with ReGrad + features (cached)
3. Trains Random Forest on features → ReGrad mapping (cached)
4. Evaluates on real ID vs OOD samples
5. Computes AUROC, AUPR, timing metrics

Usage:
    python rf_ood_experiment.py --id_dataset cifar10 --ood_dataset svhn
    python rf_ood_experiment.py --id_dataset cifar100 --ood_dataset svhn
    python rf_ood_experiment.py --id_dataset cifar10 --ood_dataset lsun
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
import torch.nn.functional as F
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score
from tqdm import tqdm
import joblib
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import dataloaders
sys.path.insert(0, str(project_root / "ood detection with gradients"))
from dataloaders import get_cifar10_loaders, get_svhn_loaders, get_cifar100_loaders, get_lsun_resize_loaders

# Import models
sys.path.insert(0, str(project_root / "RESNET_CIFAR_10"))
from model_resnet_cifar import ResNetCIFAR

sys.path.insert(0, str(project_root / "RESNET_CIFAR100"))
from model_resnet_cifar100 import ResNet56_CIFAR100


# ============================================================================
# CONFIGURATION
# ============================================================================

# Helper function for LSUN loader (needs special root path)
def get_lsun_loaders_wrapper(batch_size=64, download=True, **kwargs):
    """Wrapper for LSUN loader with correct root path
    
    Note: LSUN doesn't support 'augment' parameter, and 'download' is ignored
    since LSUN must be manually downloaded.
    """
    root = str(Path(__file__).parent.parent / "data" / "LSUN")
    return get_lsun_resize_loaders(
        root=root,
        batch_size=batch_size,
        num_workers=0
    )

DATASET_CONFIGS = {
    'cifar10': {
        'name': 'CIFAR-10',
        'loader_fn': get_cifar10_loaders,
        'num_classes': 10,
        'model_type': 'resnet18',
        'model_path': '../RESNET_CIFAR_10/resnet18_cifar10_best.pth'
    },
    'cifar100': {
        'name': 'CIFAR-100',
        'loader_fn': get_cifar100_loaders,
        'num_classes': 100,
        'model_type': 'resnet56',
        'model_path': '../RESNET_CIFAR100/resnet56_cifar100_pretrained.pth'
    },
    'svhn': {
        'name': 'SVHN',
        'loader_fn': get_svhn_loaders,
        'num_classes': 10,
        'model_type': 'resnet18',
        'model_path': '../RESNET_SVHN/resnet18_svhn_best.pth'
    },
    'lsun': {
        'name': 'LSUN-resize',
        'loader_fn': get_lsun_loaders_wrapper,
        'num_classes': 10,  # Not used (LSUN is only OOD)
        'model_type': None,
        'model_path': None
    }
}

# Feature names (59 total - matching rf_train.ipynb)
# Basic features (30) - extracted from softmax/logits without perturbations
BASIC_FEATURES = [
    'entropy', 'top1_prob', 'margin_1_mean', 'renyi_entropy_alpha2',
    'perplexity', 'prob_skewness', 'prob_kurtosis', 'prob_iqr',
    'confidence_consistency', 'tv_distance_uniform', 'kl_divergence_uniform',
    'js_divergence_uniform', 'hellinger_distance_uniform', 'chi_squared_uniform',
    'top5_sum', 'top3_prob', 'top2_prob', 'margin_1_2', 'margin_2_3',
    'gini', 'pred_class_2nd', 'pred_class_3rd', 'logit_std', 'logit_mean',
    'logit_max', 'logit_range', 'prob_std', 'prob_max_ratio', 'prob_mean',
    'pred_class',
]

# Perturbation features (29) - extracted from noise-perturbed inputs
PERTURBATION_FEATURES = [
    'prob_change_slope', 'prob_change_intercept', 'prob_change_r2',
    'prob_change_variance', 'prob_change_max',
    'entropy_mean_noisy', 'entropy_change', 'entropy_variance',
    'confidence_original', 'confidence_drop_mean', 'confidence_drop_max',
    'margin_original', 'prediction_flip_rate', 'vote_entropy',
    'quadratic_coef', 'auc_instability', 'prob_change_l1', 'prob_change_l2',
    'max_class_prob_change', 'pred_class_prob_change',
    'js_change', 'js_slope', 'js_auc',
    'hellinger_change', 'hellinger_slope', 'hellinger_auc',
    'tv_change', 'tv_slope', 'tv_auc',
]

# All features (59) - basic + perturbation
ALL_FEATURES = BASIC_FEATURES + PERTURBATION_FEATURES

# RF hyperparameters (from rf_train.ipynb)
PARAM_GRID = {
    'n_estimators': [50, 100, 200, 300],
    'max_depth': [5, 10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None]
}

# Augmentation parameters
# Strategy: Train RF on clean ID vs heavily augmented OOD (from same dataset)
# Then evaluate on real OOD datasets
AUGMENTATION_CONFIG = {
    'num_id': 500,            # Clean ID samples (no augmentation)
    'num_ood_per_type': 100,  # OOD samples per augmentation type
    # Augmentation types for OOD (heavily augmented = OOD)
    'augmentation_types': ['mixup', 'cutmix', 'fmix', 'puzzlemix', 'gaussian_noise', 'salt_pepper_noise'],
    # Mixup parameters
    'mixup_alpha': 0.2,
    'mixup_beta': 0.2,
    # CutMix parameters
    'cutmix_alpha': 1.0,
    # Noise parameters (strong noise for OOD)
    'gaussian_noise_std': 0.5,  # Strong noise
    'salt_pepper_prob': 0.3,    # Strong salt-and-pepper
}

# ReGrad computation parameters
REGRAD_CONFIG = {
    'n_samples': 5,
    'sigma': 0.05,
    'lambd': 0.2
}


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(text)
    print("="*80)


def get_cache_paths(id_dataset, ood_dataset, use_perturbations=True):
    """Get cache file paths
    
    Training data and RF model are cached per ID dataset (shared across OOD datasets).
    Results are cached per ID/OOD pair.
    
    Structure:
        RF/
        ├── cifar10/                    # All features (59)
        │   ├── augmented_dataset.csv
        │   ├── augmented_metadata.json
        │   └── rf_model.pkl
        ├── cifar10_basic/              # Basic features only (30)
        │   ├── augmented_dataset.csv
        │   ├── augmented_metadata.json
        │   └── rf_model.pkl
        └── results/
            ├── rf_cifar10_svhn_results.json
            └── rf_cifar10_svhn_basic_results.json
    """
    # Add suffix for basic features
    suffix = "" if use_perturbations else "_basic"
    
    # Training data and model are ID-specific (shared across OOD datasets)
    training_cache_dir = Path("epistemic_experiments/RF") / f"{id_dataset}{suffix}"
    
    # Results are pair-specific
    results_dir = Path("epistemic_experiments/RF/results")
    
    return {
        'training_dir': training_cache_dir,
        'dataset': training_cache_dir / 'augmented_dataset.csv',
        'metadata': training_cache_dir / 'augmented_metadata.json',
        'model': training_cache_dir / 'rf_model.pkl',
        'results_dir': results_dir,
        'results': results_dir / f"rf_{id_dataset}_{ood_dataset}{suffix}_results.json"
    }


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model(model_path, num_classes, device):
    """Load pre-trained model (NO training)"""
    if num_classes == 10:
        # CIFAR-10 or SVHN: use ResNetCIFAR (ResNet-18)
        model = ResNetCIFAR()
    elif num_classes == 100:
        # CIFAR-100: use ResNet56_CIFAR100
        model = ResNet56_CIFAR100(num_classes=100)
    else:
        raise ValueError(f"Unsupported num_classes: {num_classes}")
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()  # Evaluation mode only
    return model


# ============================================================================
# REGRAD COMPUTATION
# ============================================================================

def compute_regrad(model, x, device, n_samples=5, sigma=0.05, lambd=0.2):
    """
    Compute ReGrad score for a single input
    
    Args:
        model: Pre-trained model
        x: Input tensor [1, C, H, W]
        device: Device
        n_samples: Number of perturbation samples
        sigma: Perturbation noise level
        lambd: Layer weighting parameter
    
    Returns:
        ReGrad score (float)
    """
    model.eval()
    x = x.to(device).requires_grad_(True)
    
    # Generate perturbed samples
    noise = torch.randn(n_samples, *x.shape[1:]).to(device) * sigma
    x_perturbed = x.repeat(n_samples, 1, 1, 1) + noise
    x_batch = torch.cat([x, x_perturbed])
    
    # Forward pass
    outputs = model(x_batch)
    probs = F.softmax(outputs, dim=1)
    avg_probs = probs.mean(dim=0)
    weights = torch.sqrt(avg_probs)
    
    # Compute weighted gradient norms
    total_regrad_score = 0.0
    num_classes = probs.shape[1]
    
    # Get model layers
    layers = []
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            layers.append(module)
    
    for c in range(num_classes):
        if weights[c] < 1e-4:
            continue
        
        model.zero_grad()
        log_p = torch.log(probs[:, c] + 1e-10).mean()
        log_p.backward(retain_graph=True)
        
        class_score = 0.0
        for l, layer in enumerate(layers):
            if layer.weight.grad is not None:
                grad_norm = torch.norm(layer.weight.grad, p=2).item()
                a_l = np.exp(lambd * (l + 1))
                class_score += a_l * grad_norm
        
        total_regrad_score += weights[c].item() * class_score
    
    return total_regrad_score


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def extract_basic_features(model, x, device):
    """Extract basic features from model output"""
    model.eval()
    with torch.no_grad():
        x = x.to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    
    # Sort probabilities
    sorted_probs = np.sort(probs)[::-1]
    
    # Compute features
    features = {}
    
    # Entropy and confidence
    features['entropy'] = -np.sum(probs * np.log(probs + 1e-10))
    features['top1_prob'] = sorted_probs[0]
    features['top2_prob'] = sorted_probs[1] if len(sorted_probs) > 1 else 0
    features['top3_prob'] = sorted_probs[2] if len(sorted_probs) > 2 else 0
    features['top5_sum'] = np.sum(sorted_probs[:5])
    
    # Margins
    features['margin_1_2'] = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else sorted_probs[0]
    features['margin_2_3'] = sorted_probs[1] - sorted_probs[2] if len(sorted_probs) > 2 else 0
    features['margin_1_mean'] = sorted_probs[0] - np.mean(sorted_probs[1:])
    
    # Statistical features
    features['prob_mean'] = np.mean(probs)
    features['prob_std'] = np.std(probs)
    features['prob_skewness'] = ((probs - np.mean(probs))**3).mean() / (np.std(probs)**3 + 1e-10)
    features['prob_kurtosis'] = ((probs - np.mean(probs))**4).mean() / (np.std(probs)**4 + 1e-10)
    features['prob_iqr'] = np.percentile(probs, 75) - np.percentile(probs, 25)
    features['prob_max_ratio'] = sorted_probs[0] / (sorted_probs[1] + 1e-10)
    
    # Divergences from uniform
    uniform = np.ones_like(probs) / len(probs)
    features['kl_divergence_uniform'] = np.sum(probs * np.log((probs + 1e-10) / (uniform + 1e-10)))
    features['js_divergence_uniform'] = 0.5 * (
        np.sum(probs * np.log((probs + 1e-10) / ((probs + uniform) / 2 + 1e-10))) +
        np.sum(uniform * np.log((uniform + 1e-10) / ((probs + uniform) / 2 + 1e-10)))
    )
    features['tv_distance_uniform'] = 0.5 * np.sum(np.abs(probs - uniform))
    features['hellinger_distance_uniform'] = np.sqrt(0.5 * np.sum((np.sqrt(probs) - np.sqrt(uniform))**2))
    features['chi_squared_uniform'] = np.sum((probs - uniform)**2 / (uniform + 1e-10))
    
    # Other features
    features['gini'] = 1 - np.sum(probs**2)
    features['perplexity'] = 2**features['entropy']
    features['renyi_entropy_alpha2'] = -np.log(np.sum(probs**2) + 1e-10)
    features['confidence_consistency'] = 1 - features['entropy'] / np.log(len(probs))
    
    # Predicted classes
    features['pred_class'] = np.argmax(probs)
    features['pred_class_2nd'] = np.argsort(probs)[-2] if len(probs) > 1 else 0
    features['pred_class_3rd'] = np.argsort(probs)[-3] if len(probs) > 2 else 0
    
    # Logit features
    logits_np = logits.cpu().numpy()[0]
    features['logit_mean'] = np.mean(logits_np)
    features['logit_std'] = np.std(logits_np)
    features['logit_max'] = np.max(logits_np)
    features['logit_range'] = np.max(logits_np) - np.min(logits_np)
    
    return features


def extract_perturbation_features(model, x, device, noise_levels=[0.0, 0.05, 0.1, 0.15, 0.2], n_samples=10):
    """Extract perturbation-response features"""
    model.eval()
    x = x.to(device)
    
    # Get original prediction
    with torch.no_grad():
        orig_logits = model(x)
        orig_probs = F.softmax(orig_logits, dim=1).cpu().numpy()[0]
    
    orig_pred = np.argmax(orig_probs)
    orig_confidence = orig_probs[orig_pred]
    orig_entropy = -np.sum(orig_probs * np.log(orig_probs + 1e-10))
    
    # Collect perturbed predictions
    prob_changes = []
    entropies = []
    confidences = []
    predictions = []
    
    for noise_level in noise_levels:
        level_probs = []
        level_preds = []
        
        for _ in range(n_samples):
            if noise_level > 0:
                noise = torch.randn_like(x) * noise_level
                x_noisy = x + noise
            else:
                x_noisy = x
            
            with torch.no_grad():
                noisy_logits = model(x_noisy)
                noisy_probs = F.softmax(noisy_logits, dim=1).cpu().numpy()[0]
            
            level_probs.append(noisy_probs)
            level_preds.append(np.argmax(noisy_probs))
        
        avg_probs = np.mean(level_probs, axis=0)
        prob_changes.append(np.linalg.norm(avg_probs - orig_probs))
        entropies.append(-np.sum(avg_probs * np.log(avg_probs + 1e-10)))
        confidences.append(np.max(avg_probs))
        predictions.extend(level_preds)
    
    # Fit linear regression for stability
    from scipy.stats import linregress
    if len(noise_levels) > 1:
        slope, intercept, r_value, _, _ = linregress(noise_levels, prob_changes)
        r2 = r_value**2
    else:
        slope, intercept, r2 = 0, 0, 0
    
    # Compute features
    features = {}
    features['prob_change_slope'] = slope
    features['prob_change_intercept'] = intercept
    features['prob_change_r2'] = r2
    features['prob_change_variance'] = np.var(prob_changes)
    features['prob_change_max'] = np.max(prob_changes)
    features['prob_change_l1'] = np.sum(np.abs(prob_changes))
    features['prob_change_l2'] = np.sqrt(np.sum(np.array(prob_changes)**2))
    
    features['entropy_original'] = orig_entropy
    features['entropy_mean_noisy'] = np.mean(entropies)
    features['entropy_change'] = np.mean(entropies) - orig_entropy
    features['entropy_variance'] = np.var(entropies)
    
    features['confidence_original'] = orig_confidence
    features['confidence_drop_mean'] = orig_confidence - np.mean(confidences)
    features['confidence_drop_max'] = orig_confidence - np.min(confidences)
    
    features['margin_original'] = orig_probs[np.argsort(orig_probs)[-1]] - orig_probs[np.argsort(orig_probs)[-2]]
    features['prediction_flip_rate'] = np.mean([p != orig_pred for p in predictions])
    
    # Vote entropy
    pred_counts = np.bincount(predictions, minlength=len(orig_probs))
    pred_probs = pred_counts / len(predictions)
    features['vote_entropy'] = -np.sum(pred_probs * np.log(pred_probs + 1e-10))
    
    # Quadratic fit
    if len(noise_levels) > 2:
        coeffs = np.polyfit(noise_levels, prob_changes, 2)
        features['quadratic_coef'] = coeffs[0]
    else:
        features['quadratic_coef'] = 0
    
    # AUC of instability curve
    from scipy.integrate import trapezoid
    features['auc_instability'] = trapezoid(prob_changes, noise_levels) if len(noise_levels) > 1 else 0
    
    # Class-specific changes
    features['max_class_prob_change'] = np.max([np.abs(orig_probs[i] - np.mean([p[i] for p in level_probs], axis=0)) for i in range(len(orig_probs))])
    features['pred_class_prob_change'] = np.abs(orig_probs[orig_pred] - np.mean([p[orig_pred] for p in level_probs], axis=0))
    
    # Additional divergence features
    features['js_change'] = 0
    features['js_slope'] = 0
    features['js_auc'] = 0
    features['hellinger_change'] = 0
    features['hellinger_slope'] = 0
    features['hellinger_auc'] = 0
    features['tv_change'] = 0
    features['tv_slope'] = 0
    features['tv_auc'] = 0
    
    return features


def extract_all_features(model, x, device, use_perturbations=True):
    """
    Extract features for a single input
    
    Args:
        model: Neural network model
        x: Input tensor
        device: Device (cpu/cuda)
        use_perturbations: If True, extract all 59 features (30 basic + 29 perturbation)
                          If False, extract only 30 basic features
    
    Returns:
        Dictionary of features
    """
    basic_features = extract_basic_features(model, x, device)
    
    if use_perturbations:
        perturbation_features = extract_perturbation_features(model, x, device)
        all_features = {**basic_features, **perturbation_features}
        expected_features = ALL_FEATURES
    else:
        all_features = basic_features
        expected_features = BASIC_FEATURES
    
    # Ensure all expected features are present
    for feat in expected_features:
        if feat not in all_features:
            all_features[feat] = 0.0
    
    return all_features


# ============================================================================
# AUGMENTATION FUNCTIONS
# ============================================================================

def apply_mixup(img1, img2, alpha=0.2, beta=0.2):
    """Apply Mixup augmentation"""
    lam = np.random.beta(alpha, beta)
    mixed = lam * img1 + (1 - lam) * img2
    return mixed, lam


def apply_cutmix(img1, img2, alpha=1.0):
    """Apply CutMix augmentation"""
    lam = np.random.beta(alpha, alpha)
    _, _, H, W = img1.shape
    
    # Generate random box
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    # Apply cutmix
    mixed = img1.clone()
    mixed[:, :, bby1:bby2, bbx1:bbx2] = img2[:, :, bby1:bby2, bbx1:bbx2]
    
    # Adjust lambda to actual area
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    
    return mixed, lam


def apply_fmix(img1, img2, alpha=1.0):
    """Apply FMix augmentation (simplified version using frequency masking)"""
    lam = np.random.beta(alpha, alpha)
    _, _, H, W = img1.shape
    
    # Create frequency mask (simplified - using random mask)
    mask = torch.rand(1, 1, H, W) < lam
    mask = mask.float()
    
    mixed = mask * img1 + (1 - mask) * img2
    return mixed, lam


def apply_puzzlemix(img1, img2):
    """Apply PuzzleMix augmentation (simplified version using grid mixing)"""
    _, _, H, W = img1.shape
    
    # Create grid mask
    grid_size = 4
    mask = torch.zeros(1, 1, H, W)
    
    for i in range(grid_size):
        for j in range(grid_size):
            if np.random.rand() > 0.5:
                h_start = i * (H // grid_size)
                h_end = (i + 1) * (H // grid_size)
                w_start = j * (W // grid_size)
                w_end = (j + 1) * (W // grid_size)
                mask[:, :, h_start:h_end, w_start:w_end] = 1
    
    lam = mask.mean().item()
    mixed = mask * img1 + (1 - mask) * img2
    
    return mixed, lam


def apply_gaussian_noise(img, std=0.5):
    """Apply strong Gaussian noise"""
    noise = torch.randn_like(img) * std
    noisy = torch.clamp(img + noise, 0, 1)
    return noisy


def apply_salt_pepper_noise(img, prob=0.3):
    """Apply strong salt-and-pepper noise"""
    noisy = img.clone()
    
    # Salt noise (white)
    salt_mask = torch.rand_like(img) < (prob / 2)
    noisy[salt_mask] = 1.0
    
    # Pepper noise (black)
    pepper_mask = torch.rand_like(img) < (prob / 2)
    noisy[pepper_mask] = 0.0
    
    return noisy


# ============================================================================
# DATA GENERATION
# ============================================================================

def generate_augmented_dataset(model, id_dataset, device, config, use_perturbations=True):
    """
    Generate augmented dataset with ReGrad + features
    
    Strategy:
    - ID: Clean images (no augmentation)
    - OOD: Heavily augmented images from same dataset
    
    This trains RF to distinguish clean vs augmented, then generalizes to real OOD
    
    Args:
        use_perturbations: If True, extract all 59 features. If False, only 30 basic features.
    """
    print_header("GENERATING AUGMENTED DATASET")
    print(f"Strategy: Train on clean ID vs heavily augmented OOD")
    print(f"  ID samples: {config['num_id']} (clean)")
    print(f"  OOD samples: {config['num_ood_per_type']} × {len(config['augmentation_types'])} = {config['num_ood_per_type'] * len(config['augmentation_types'])} (augmented)")
    
    # Load ID dataset (with augment parameter if supported)
    try:
        train_loader, _ = DATASET_CONFIGS[id_dataset]['loader_fn'](
            batch_size=1,
            download=True,
            augment=False
        )
    except TypeError:
        # Loader doesn't support augment parameter (e.g., SVHN, LSUN)
        train_loader, _ = DATASET_CONFIGS[id_dataset]['loader_fn'](
            batch_size=1,
            download=True
        )
    
    # Collect samples
    all_images = []
    all_labels = []
    for images, labels in train_loader:
        all_images.append(images)
        all_labels.append(labels)
        if len(all_images) >= config['num_id'] * 2:
            break
    
    all_images = torch.cat(all_images, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # Sample images for ID and OOD
    indices = np.random.choice(len(all_images), size=config['num_id'], replace=False)
    id_images = all_images[indices]
    id_labels = all_labels[indices]
    
    print(f"\nCollected {len(id_images)} images for ID and OOD generation")
    
    # Generate dataset
    dataset_records = []
    metadata_records = []
    
    # Process ID samples (clean, no augmentation)
    print("\nProcessing ID samples (clean)...")
    for idx in tqdm(range(len(id_images)), desc="ID (clean)"):
        img = id_images[idx].unsqueeze(0)
        label = id_labels[idx].item()
        
        # Compute ReGrad
        regrad_score = compute_regrad(model, img, device, **REGRAD_CONFIG)
        
        # Extract features
        features = extract_all_features(model, img, device, use_perturbations=use_perturbations)
        features['regrad'] = regrad_score
        features['is_ood'] = 0  # ID label
        
        dataset_records.append(features)
        metadata_records.append({
            'observation_id': f'id_{idx:05d}',
            'dataset_type': 'id',
            'augmentation_type': 'none',
            'source_idx_1': int(idx),
            'source_label_1': int(label)
        })
    
    # Save checkpoint after ID samples
    print(f"\n  ✓ Completed ID samples. Saving checkpoint...")
    checkpoint_df = pd.DataFrame(dataset_records)
    checkpoint_path = Path(f"epistemic_experiments/RF/.checkpoints/{id_dataset}_id_checkpoint.csv")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_df.to_csv(checkpoint_path, index=False)
    print(f"  ✓ Checkpoint saved: {checkpoint_path}")
    
    # Generate OOD samples (heavily augmented)
    print("\nGenerating OOD samples (heavily augmented)...")
    
    for aug_type in config['augmentation_types']:
        print(f"\n  Augmentation: {aug_type}")
        
        for idx in tqdm(range(config['num_ood_per_type']), desc=f"  {aug_type}"):
            # Sample random image(s)
            if aug_type in ['mixup', 'cutmix', 'fmix', 'puzzlemix']:
                # Need two images
                idx1, idx2 = np.random.choice(len(id_images), size=2, replace=False)
                img1 = id_images[idx1].unsqueeze(0)
                img2 = id_images[idx2].unsqueeze(0)
                label1 = id_labels[idx1].item()
                label2 = id_labels[idx2].item()
                
                # Apply augmentation
                if aug_type == 'mixup':
                    aug_img, lam = apply_mixup(img1, img2, config['mixup_alpha'], config['mixup_beta'])
                elif aug_type == 'cutmix':
                    aug_img, lam = apply_cutmix(img1, img2, config['cutmix_alpha'])
                elif aug_type == 'fmix':
                    aug_img, lam = apply_fmix(img1, img2)
                elif aug_type == 'puzzlemix':
                    aug_img, lam = apply_puzzlemix(img1, img2)
                
                metadata = {
                    'observation_id': f'ood_{aug_type}_{idx:05d}',
                    'dataset_type': 'ood',
                    'augmentation_type': aug_type,
                    'source_idx_1': int(idx1),
                    'source_label_1': int(label1),
                    'source_idx_2': int(idx2),
                    'source_label_2': int(label2),
                    'lambda': float(lam)
                }
            else:
                # Need one image
                idx1 = np.random.choice(len(id_images))
                img = id_images[idx1].unsqueeze(0)
                label = id_labels[idx1].item()
                
                # Apply augmentation
                if aug_type == 'gaussian_noise':
                    aug_img = apply_gaussian_noise(img, config['gaussian_noise_std'])
                elif aug_type == 'salt_pepper_noise':
                    aug_img = apply_salt_pepper_noise(img, config['salt_pepper_prob'])
                
                metadata = {
                    'observation_id': f'ood_{aug_type}_{idx:05d}',
                    'dataset_type': 'ood',
                    'augmentation_type': aug_type,
                    'source_idx_1': int(idx1),
                    'source_label_1': int(label)
                }
            
            # Compute ReGrad
            regrad_score = compute_regrad(model, aug_img, device, **REGRAD_CONFIG)
            
            # Extract features
            features = extract_all_features(model, aug_img, device, use_perturbations=use_perturbations)
            features['regrad'] = regrad_score
            features['is_ood'] = 1  # OOD label
            
            dataset_records.append(features)
            metadata_records.append(metadata)
        
        # Save checkpoint after each augmentation type
        print(f"    ✓ Completed {aug_type}. Saving checkpoint...")
        checkpoint_df = pd.DataFrame(dataset_records)
        checkpoint_path = Path(f"epistemic_experiments/RF/.checkpoints/{id_dataset}_{aug_type}_checkpoint.csv")
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_df.to_csv(checkpoint_path, index=False)
        print(f"    ✓ Checkpoint saved: {checkpoint_path}")
    
    # Create final DataFrame
    df = pd.DataFrame(dataset_records)
    
    print(f"\nGenerated dataset:")
    print(f"  Total samples: {len(df)}")
    print(f"  ID samples: {(df['is_ood'] == 0).sum()}")
    print(f"  OOD samples: {(df['is_ood'] == 1).sum()}")
    print(f"  Features: {len(ALL_FEATURES)}")
    print(f"  ReGrad range: [{df['regrad'].min():.2f}, {df['regrad'].max():.2f}]")
    
    return df, metadata_records


# ============================================================================
# RF TRAINING
# ============================================================================

def train_rf_with_gridsearch(df, feature_list, random_state=42):
    """
    Train Random Forest with GridSearchCV
    
    Args:
        df: DataFrame with features and regrad scores
        feature_list: List of feature names to use (BASIC_FEATURES or ALL_FEATURES)
        random_state: Random seed
    """
    print_header("TRAINING RANDOM FOREST")
    
    print(f"Using {len(feature_list)} features: {'BASIC (30)' if len(feature_list) == 30 else 'ALL (59)'}")
    
    # Prepare data
    X = df[feature_list]
    y = df['regrad']
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, random_state=random_state, shuffle=True
    )
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Grid search
    n_combinations = len(PARAM_GRID['n_estimators']) * len(PARAM_GRID['max_depth']) * len(PARAM_GRID['min_samples_split']) * len(PARAM_GRID['min_samples_leaf']) * len(PARAM_GRID['max_features'])
    print(f"\nRunning GridSearchCV with {n_combinations} combinations...")
    print(f"Total fits: {n_combinations * 5} (5-fold CV)")
    print(f"This will take approximately {n_combinations * 5 * 0.5 / 60:.1f} minutes...")
    
    rf = RandomForestRegressor(random_state=random_state, n_jobs=-1)
    grid_search = GridSearchCV(
        rf, PARAM_GRID, cv=5, scoring='r2', verbose=2, n_jobs=-1  # verbose=2 for more output
    )
    
    print("\nTraining in progress (verbose output below):")
    grid_search.fit(X_train, y_train)
    
    # Best model
    best_rf = grid_search.best_estimator_
    
    # Evaluate
    train_score = best_rf.score(X_train, y_train)
    test_score = best_rf.score(X_test, y_test)
    
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Train R²: {train_score:.4f}")
    print(f"Test R²: {test_score:.4f}")
    
    return best_rf, grid_search.best_params_


def extract_feature_importance(rf_model, feature_list, save_dir):
    """
    Extract and visualize feature importance from trained RF model
    
    Args:
        rf_model: Trained RandomForestRegressor
        feature_list: List of feature names (BASIC_FEATURES or ALL_FEATURES)
        save_dir: Directory to save results
    
    Returns:
        DataFrame with feature importances sorted by importance
    """
    print_header("FEATURE IMPORTANCE ANALYSIS")
    
    # Extract importances
    importances = rf_model.feature_importances_
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_list,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    # Print top 20
    print("\nTop 20 Most Important Features:")
    print("="*60)
    for idx, row in importance_df.head(20).iterrows():
        print(f"{row['feature']:30s} {row['importance']:.4f} ({row['importance']*100:.2f}%)")
    
    # Save to CSV
    csv_path = save_dir / 'feature_importance.csv'
    importance_df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved feature importance to: {csv_path}")
    
    # Create visualization - Top 20 features
    plt.figure(figsize=(12, 8))
    top_20 = importance_df.head(20)
    plt.barh(range(len(top_20)), top_20['importance'].values)
    plt.yticks(range(len(top_20)), top_20['feature'].values)
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(f'Top 20 Feature Importances (Total: {len(feature_list)} features)', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()  # Highest importance at top
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    plot_path = save_dir / 'feature_importance_top20.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved feature importance plot to: {plot_path}")
    
    # Create cumulative importance plot
    plt.figure(figsize=(10, 6))
    cumsum = importance_df['importance'].cumsum()
    plt.plot(range(1, len(cumsum) + 1), cumsum.values, linewidth=2)
    plt.axhline(y=0.9, color='r', linestyle='--', label='90% threshold')
    plt.axhline(y=0.95, color='orange', linestyle='--', label='95% threshold')
    plt.xlabel('Number of Features', fontsize=12)
    plt.ylabel('Cumulative Importance', fontsize=12)
    plt.title('Cumulative Feature Importance', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    # Save cumulative plot
    cumsum_path = save_dir / 'feature_importance_cumulative.png'
    plt.savefig(cumsum_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved cumulative importance plot to: {cumsum_path}")
    
    # Calculate how many features needed for 90% and 95% importance
    n_90 = (cumsum >= 0.9).argmax() + 1
    n_95 = (cumsum >= 0.95).argmax() + 1
    
    print(f"\nFeature Selection Insights:")
    print(f"  Features for 90% importance: {n_90}/{len(feature_list)}")
    print(f"  Features for 95% importance: {n_95}/{len(feature_list)}")
    
    # Save summary JSON
    summary = {
        'total_features': len(feature_list),
        'top_10_features': importance_df.head(10)[['feature', 'importance']].to_dict('records'),
        'features_for_90_percent': int(n_90),
        'features_for_95_percent': int(n_95),
        'top_feature': importance_df.iloc[0]['feature'],
        'top_feature_importance': float(importance_df.iloc[0]['importance'])
    }
    
    json_path = save_dir / 'feature_importance_summary.json'
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved feature importance summary to: {json_path}")
    
    return importance_df


# ============================================================================
# EVALUATION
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


def compute_rf_uncertainty(rf_model, model, images, device, feature_list, use_perturbations=True):
    """
    Compute RF uncertainty scores for images
    
    Args:
        rf_model: Trained Random Forest model
        model: Neural network model
        images: Input images
        device: Device (cpu/cuda)
        feature_list: List of feature names to use (BASIC_FEATURES or ALL_FEATURES)
        use_perturbations: If True, extract all features. If False, only basic features.
    """
    uncertainties = []
    times = []
    
    for img in tqdm(images, desc="Processing", unit="img", leave=False):
        img_batch = img.unsqueeze(0)
        
        start_time = time.time()
        
        # Extract features
        features = extract_all_features(model, img_batch, device, use_perturbations=use_perturbations)
        # Use DataFrame to maintain feature names (avoids sklearn warning)
        feature_vector = pd.DataFrame([[features[f] for f in feature_list]], columns=feature_list)
        
        # Predict with RF
        uncertainty = rf_model.predict(feature_vector)[0]
        
        elapsed = time.time() - start_time
        
        uncertainties.append(uncertainty)
        times.append(elapsed)
    
    return np.array(uncertainties), np.mean(times) * 1000  # Convert to ms


def run_single_experiment(rf_model, model, id_dataset, ood_dataset, device, run_idx, seed, feature_list, use_perturbations=True):
    """Run single evaluation experiment"""
    print_header(f"RUN {run_idx + 1}/3")
    
    # Load datasets
    id_loader_fn = DATASET_CONFIGS[id_dataset]['loader_fn']
    ood_loader_fn = DATASET_CONFIGS[ood_dataset]['loader_fn']
    
    # Load ID dataset (with augment parameter if supported)
    try:
        _, id_test_loader = id_loader_fn(batch_size=64, download=True, augment=False)
    except TypeError:
        _, id_test_loader = id_loader_fn(batch_size=64, download=True)
    
    # Load OOD dataset (with augment parameter if supported)
    try:
        _, ood_test_loader = ood_loader_fn(batch_size=64, download=True, augment=False)
    except TypeError:
        _, ood_test_loader = ood_loader_fn(batch_size=64, download=True)
    
    # Collect samples
    print("Collecting samples...")
    id_images, _ = collect_samples(id_test_loader, 200, seed)
    ood_images, _ = collect_samples(ood_test_loader, 200, seed + 1000)
    
    print(f"  ID samples:   {len(id_images)}")
    print(f"  OOD samples:  {len(ood_images)}")
    
    # Compute uncertainties
    print("\nProcessing ID samples...")
    id_uncertainties, id_time = compute_rf_uncertainty(rf_model, model, id_images, device, feature_list, use_perturbations)
    
    print("Processing OOD samples...")
    ood_uncertainties, ood_time = compute_rf_uncertainty(rf_model, model, ood_images, device, feature_list, use_perturbations)
    
    avg_time = (id_time + ood_time) / 2
    
    # Compute metrics
    labels = np.concatenate([np.zeros(len(id_uncertainties)), np.ones(len(ood_uncertainties))])
    scores = np.concatenate([id_uncertainties, ood_uncertainties])
    
    auroc = roc_auc_score(labels, scores) * 100
    aupr = average_precision_score(labels, scores) * 100
    
    print(f"\nResults:")
    print(f"  AUROC: {auroc:.2f}%")
    print(f"  AUPR:  {aupr:.2f}%")
    print(f"  Time:  {avg_time:.1f} ms/sample")
    
    return {
        'auroc': auroc,
        'aupr': aupr,
        'time_ms': avg_time,
        'num_id_samples': len(id_images),
        'num_ood_samples': len(ood_images)
    }


def run_ood_evaluation(rf_model, model, id_dataset, ood_dataset, device, num_runs=3, feature_list=ALL_FEATURES, use_perturbations=True, seeds=None):
    """Run complete OOD evaluation
    
    Args:
        rf_model: Trained Random Forest model
        model: Pre-trained neural network
        id_dataset: ID dataset name
        ood_dataset: OOD dataset name
        device: torch device
        num_runs: Number of independent runs
        feature_list: List of feature names to use
        use_perturbations: Whether perturbation features were used
        seeds: List of random seeds (if None, uses default [42, 123, 456])
    """
    print_header("EVALUATION")
    
    individual_runs = []
    if seeds is None:
        seeds = [42, 123, 456]  # Default seeds
    
    for run_idx in range(num_runs):
        result = run_single_experiment(
            rf_model, model, id_dataset, ood_dataset, device, run_idx, seeds[run_idx],
            feature_list, use_perturbations
        )
        individual_runs.append(result)
    
    # Aggregate results
    auroc_values = [r['auroc'] for r in individual_runs]
    aupr_values = [r['aupr'] for r in individual_runs]
    time_values = [r['time_ms'] for r in individual_runs]
    
    results = {
        "RF": {
            "metrics": {
                "auroc": {
                    "mean": float(np.mean(auroc_values)),
                    "std": float(np.std(auroc_values)),
                    "values": auroc_values
                },
                "aupr": {
                    "mean": float(np.mean(aupr_values)),
                    "std": float(np.std(aupr_values)),
                    "values": aupr_values
                },
                "time_ms": {
                    "mean": float(np.mean(time_values)),
                    "std": float(np.std(time_values)),
                    "values": time_values
                }
            },
            "metadata": {
                "name": "Random Forest",
                "formula": "RF(φ(x)) where φ(x) are 59 perturbation-response features",
                "description": f"Random Forest trained on clean ID ({AUGMENTATION_CONFIG['num_id']} samples) vs heavily augmented OOD ({AUGMENTATION_CONFIG['num_ood_per_type'] * len(AUGMENTATION_CONFIG['augmentation_types'])} samples: {', '.join(AUGMENTATION_CONFIG['augmentation_types'])})",
                "device": str(device),
                "n_features": len(ALL_FEATURES),
                "augmentation_config": AUGMENTATION_CONFIG,
                "regrad_config": REGRAD_CONFIG,
                "training_strategy": "Train on clean vs augmented from same dataset, evaluate on real OOD"
            },
            "individual_runs": individual_runs
        }
    }
    
    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Random Forest OOD Detection Experiment')
    parser.add_argument('--id_dataset', type=str, required=True, choices=['cifar10', 'cifar100', 'svhn'],
                        help='ID dataset (model trained on this)')
    parser.add_argument('--ood_dataset', type=str, required=True, choices=['cifar10', 'cifar100', 'svhn', 'lsun'],
                        help='OOD dataset')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu or cuda)')
    parser.add_argument('--force_regenerate', action='store_true', help='Force regenerate cached data')
    parser.add_argument('--no-perturbations', action='store_true',
                        help='Use only 30 basic features (no perturbation features). Faster but may be less accurate.')
    
    args = parser.parse_args()
    
    # Determine feature set
    use_perturbations = not args.no_perturbations
    feature_list = BASIC_FEATURES if args.no_perturbations else ALL_FEATURES
    num_features = len(feature_list)
    
    # Print configuration
    print_header(f"EPISTEMIC UNCERTAINTY EXPERIMENT: {DATASET_CONFIGS[args.id_dataset]['name']} → {DATASET_CONFIGS[args.ood_dataset]['name']} (Random Forest)")
    
    print("\nConfiguration:")
    print(f"  ID Dataset:     {DATASET_CONFIGS[args.id_dataset]['name']}")
    print(f"  OOD Dataset:    {DATASET_CONFIGS[args.ood_dataset]['name']}")
    print(f"  Model:          {DATASET_CONFIGS[args.id_dataset]['model_type']} (pre-trained)")
    print(f"  Device:         {args.device}")
    print(f"  Features:       {num_features} ({'BASIC only' if args.no_perturbations else 'ALL (basic + perturbation)'})")
    print(f"  Num Runs:       3")
    print(f"  Samples/Run:    200 ID + 200 OOD")
    print(f"  Features:       {len(ALL_FEATURES)}")
    
    # Get cache paths
    paths = get_cache_paths(args.id_dataset, args.ood_dataset, use_perturbations=use_perturbations)
    
    # Check cache
    print_header("CHECKING CACHE")
    
    cache_exists = paths['dataset'].exists() and paths['model'].exists()
    
    if cache_exists and not args.force_regenerate:
        print(f"✓ Found cached dataset: {paths['dataset']}")
        print(f"✓ Found trained RF model: {paths['model']}")
    else:
        if args.force_regenerate:
            print("✗ Force regenerate flag set")
        else:
            print(f"✗ Cache not found")
    
    # Load model
    print_header("LOADING MODEL")
    device = torch.device(args.device)
    model = load_model(
        DATASET_CONFIGS[args.id_dataset]['model_path'],
        DATASET_CONFIGS[args.id_dataset]['num_classes'],
        device
    )
    print(f"✓ Loaded pre-trained {DATASET_CONFIGS[args.id_dataset]['model_type']}")
    
    # Load or generate dataset
    if cache_exists and not args.force_regenerate:
        print_header("LOADING CACHED DATA")
        df = pd.read_csv(paths['dataset'])
        print(f"✓ Loaded dataset: {len(df)} samples, {num_features} features")
        
        with open(paths['metadata'], 'r') as f:
            metadata = json.load(f)
        print(f"✓ Loaded metadata: {len(metadata)} records")
    else:
        # Generate dataset
        df, metadata = generate_augmented_dataset(
            model, args.id_dataset, device, AUGMENTATION_CONFIG, use_perturbations=use_perturbations
        )
        
        # Save to cache
        paths['training_dir'].mkdir(parents=True, exist_ok=True)
        df.to_csv(paths['dataset'], index=False)
        
        with open(paths['metadata'], 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✓ Saved dataset to: {paths['dataset']}")
        print(f"✓ Saved metadata to: {paths['metadata']}")
    
    # Train or load RF
    if paths['model'].exists() and not args.force_regenerate:
        print_header("LOADING RF MODEL")
        rf_model = joblib.load(paths['model'])
        print(f"✓ Loaded trained RF model")
    else:
        rf_model, best_params = train_rf_with_gridsearch(df, feature_list)
        
        # Extract and save feature importance
        extract_feature_importance(rf_model, feature_list, paths['training_dir'])
        
        # Save model
        joblib.dump(rf_model, paths['model'])
        print(f"\n✓ Saved RF model to: {paths['model']}")
    
    # Run evaluation
    results = run_ood_evaluation(
        rf_model, model, args.id_dataset, args.ood_dataset, device, num_runs=3,
        feature_list=feature_list, use_perturbations=use_perturbations
    )
    
    # Add best params if available
    if hasattr(rf_model, 'get_params'):
        results['RF']['metadata']['best_rf_params'] = {
            k: v for k, v in rf_model.get_params().items()
            if k in ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf', 'max_features']
        }
    
    # Save results
    paths['results_dir'].mkdir(parents=True, exist_ok=True)
    with open(paths['results'], 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print final results
    print_header("FINAL RESULTS")
    print(f"\nRandom Forest:")
    print(f"  AUROC: {results['RF']['metrics']['auroc']['mean']:.2f} ± {results['RF']['metrics']['auroc']['std']:.2f}%")
    print(f"  AUPR:  {results['RF']['metrics']['aupr']['mean']:.2f} ± {results['RF']['metrics']['aupr']['std']:.2f}%")
    print(f"  Time:  {results['RF']['metrics']['time_ms']['mean']:.1f} ± {results['RF']['metrics']['time_ms']['std']:.1f} ms/sample")
    
    print(f"\n✓ Results saved to: {paths['results']}")
    print("="*80)


if __name__ == "__main__":
    main()

