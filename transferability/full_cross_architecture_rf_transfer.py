#!/usr/bin/env python3
"""
Complete Cross-Architecture RF Transfer Analysis

This script:
1. Trains RF models on each architecture (CNN, ResNet18, ViT)
2. Tests each RF on all other architectures
3. Generates complete transfer matrix like in the paper

Usage:
    python full_cross_architecture_rf_transfer.py --n_train 300 --n_test 200
    python full_cross_architecture_rf_transfer.py --n_train 500 --n_test 300 --device cuda
"""

import sys
import os
import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import timm
import joblib
from scipy.stats import pearsonr, spearmanr, linregress
from scipy.integrate import trapezoid
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import models
sys.path.insert(0, str(project_root / "SIMPLE_NET_MNIST"))
from model import REGradModel

sys.path.insert(0, str(project_root / "RESNET_CIFAR_10"))
from model_resnet_cifar import ResNetCIFAR


# ============================================================================
# Feature Extraction (59 features - same as RF training)
# ============================================================================

def extract_basic_features(model, x, device):
    """Extract 30 basic features from model output"""
    model.eval()
    with torch.no_grad():
        x = x.to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    
    sorted_probs = np.sort(probs)[::-1]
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
    """Extract 29 perturbation-response features"""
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
    level_probs = []
    
    for noise_level in noise_levels:
        level_probs_list = []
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
            
            level_probs_list.append(noisy_probs)
            level_preds.append(np.argmax(noisy_probs))
        
        avg_probs = np.mean(level_probs_list, axis=0)
        prob_changes.append(np.linalg.norm(avg_probs - orig_probs))
        entropies.append(-np.sum(avg_probs * np.log(avg_probs + 1e-10)))
        confidences.append(np.max(avg_probs))
        predictions.extend(level_preds)
        level_probs.append(level_probs_list)
    
    # Fit linear regression for stability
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
    features['auc_instability'] = trapezoid(prob_changes, noise_levels) if len(noise_levels) > 1 else 0
    
    # Class-specific changes
    all_level_probs = [p for sublist in level_probs for p in sublist]
    features['max_class_prob_change'] = np.max([np.abs(orig_probs[i] - np.mean([p[i] for p in all_level_probs])) for i in range(len(orig_probs))])
    features['pred_class_prob_change'] = np.abs(orig_probs[orig_pred] - np.mean([p[orig_pred] for p in all_level_probs]))
    
    # Additional divergence features (placeholders)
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


def extract_all_features(model, x, device):
    """Extract all 59 features for a single input"""
    basic_features = extract_basic_features(model, x, device)
    perturbation_features = extract_perturbation_features(model, x, device)
    
    all_features = {**basic_features, **perturbation_features}
    return all_features


# Feature order (must match RF training)
ALL_FEATURES = [
    # Basic features (30)
    'entropy', 'top1_prob', 'margin_1_mean', 'renyi_entropy_alpha2',
    'perplexity', 'prob_skewness', 'prob_kurtosis', 'prob_iqr',
    'confidence_consistency', 'tv_distance_uniform', 'kl_divergence_uniform',
    'js_divergence_uniform', 'hellinger_distance_uniform', 'chi_squared_uniform',
    'top5_sum', 'top3_prob', 'top2_prob', 'margin_1_2', 'margin_2_3',
    'gini', 'pred_class_2nd', 'pred_class_3rd', 'logit_std', 'logit_mean',
    'logit_max', 'logit_range', 'prob_std', 'prob_max_ratio', 'prob_mean',
    'pred_class',
    
    # Perturbation features (29)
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


# ============================================================================
# ReGrad Calculation
# ============================================================================

def calculate_regrad(model, x, device, n_samples=5, sigma=0.05, lambd=0.2):
    """Calculate ReGrad score for any model (with or without get_layers())"""
    model.eval()
    x = x.to(device).requires_grad_(True)
    
    noise = torch.randn(n_samples, *x.shape[1:]).to(device) * sigma
    x_perturbed = x.repeat(n_samples, 1, 1, 1) + noise
    x_batch = torch.cat([x, x_perturbed])

    outputs = model(x_batch)
    probs = F.softmax(outputs, dim=1)
    avg_probs = probs.mean(dim=0)
    weights = torch.sqrt(avg_probs)
    
    total_regrad_score = 0.0
    
    # Get layers - handle both models with get_layers() and without
    if hasattr(model, 'get_layers'):
        # CNN and ResNet have get_layers()
        layers = model.get_layers()
        
        for c in range(10):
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
    else:
        # ViT and other models - use all parameters
        params_with_grad = [p for p in model.parameters() if p.requires_grad]
        
        for c in range(10):
            if weights[c] < 1e-4:
                continue
            
            model.zero_grad()
            log_p = torch.log(probs[:, c] + 1e-10).mean()
            log_p.backward(retain_graph=True)
            
            class_score = 0.0
            for l, param in enumerate(params_with_grad):
                if param.grad is not None:
                    grad_norm = torch.norm(param.grad, p=2).item()
                    # Normalize layer index for ViT (many more parameters)
                    a_l = np.exp(lambd * (l + 1) / len(params_with_grad))
                    class_score += a_l * grad_norm
            
            total_regrad_score += weights[c].item() * class_score
        
    return total_regrad_score


# ============================================================================
# Model Loading
# ============================================================================

def load_cnn_model(device):
    """Load trained MNIST CNN model."""
    model = REGradModel().to(device)
    model_path = project_root / "SIMPLE_NET_MNIST" / "mnist_model.pth"
    
    if not model_path.exists():
        raise FileNotFoundError(f"CNN model not found: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def load_resnet_model(device):
    """Load trained ResNet18 model."""
    model = ResNetCIFAR().to(device)
    model_path = project_root / "RESNET_CIFAR_10" / "resnet18_cifar10_best.pth"
    
    if not model_path.exists():
        raise FileNotFoundError(f"ResNet model not found: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def load_vit_model(device):
    """Load trained ViT model."""
    model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=10)
    model = model.to(device)
    model_path = project_root / "VIT_CIFAR_10" / "vit_cifar10_finetuned.pth"
    
    if not model_path.exists():
        raise FileNotFoundError(f"ViT model not found: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


# ============================================================================
# Dataset Loading
# ============================================================================

def load_mnist_dataset(n_samples, seed=42):
    """Load MNIST dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    np.random.seed(seed)
    indices = np.random.choice(len(dataset), n_samples, replace=False)
    subset = torch.utils.data.Subset(dataset, indices)
    
    return subset


def load_cifar10_dataset(n_samples, seed=42, resize=32):
    """Load CIFAR-10 dataset."""
    if resize == 32:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize(resize),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    
    dataset = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    np.random.seed(seed)
    indices = np.random.choice(len(dataset), n_samples, replace=False)
    subset = torch.utils.data.Subset(dataset, indices)
    
    return subset


# ============================================================================
# Feature Extraction and RF Training
# ============================================================================

def extract_features_and_regrad(model, dataset, model_name, device):
    """Extract 59 features and compute true ReGrad."""
    print(f"  Extracting features from {model_name}...")
    
    features_list = []
    regrad_list = []
    
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
    
    for idx, (x, _) in enumerate(tqdm(loader, desc=f"  {model_name}", leave=False)):
        x = x.to(device)
        
        # Extract all 59 features
        features = extract_all_features(model, x, device)
        feature_vector = [features[name] for name in ALL_FEATURES]
        features_list.append(feature_vector)
        
        # Calculate true ReGrad
        regrad = calculate_regrad(model, x, device)
        regrad_list.append(regrad)
    
    features_array = np.array(features_list)
    regrad_array = np.array(regrad_list)
    
    print(f"  ✓ {model_name}: {len(features_array)} samples, ReGrad range [{regrad_array.min():.2f}, {regrad_array.max():.2f}]")
    
    return features_array, regrad_array


def train_rf_model(features, regrad, model_name):
    """Train Random Forest model."""
    print(f"  Training RF on {model_name}...")
    
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    rf_model.fit(features, regrad)
    
    # Compute training R²
    train_pred = rf_model.predict(features)
    train_r2 = r2_score(regrad, train_pred)
    
    print(f"  ✓ RF trained on {model_name}: Training R² = {train_r2:.4f}")
    
    return rf_model


# ============================================================================
# Evaluation
# ============================================================================

def compute_metrics(y_true, y_pred):
    """Compute evaluation metrics."""
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    pearson_r, _ = pearsonr(y_true, y_pred)
    spearman_rho, _ = spearmanr(y_true, y_pred)
    
    return {
        'r2': float(r2),
        'mae': float(mae),
        'pearson_r': float(pearson_r),
        'spearman_rho': float(spearman_rho)
    }


def evaluate_transfer(rf_model, source_name, target_features, target_regrad, target_name):
    """Evaluate RF transfer from source to target."""
    predictions = rf_model.predict(target_features)
    metrics = compute_metrics(target_regrad, predictions)
    
    print(f"  {source_name} → {target_name}: R²={metrics['r2']:.2f}, "
          f"Pearson r={metrics['pearson_r']:.2f}, Spearman ρ={metrics['spearman_rho']:.2f}")
    
    return metrics, predictions


# ============================================================================
# Visualization
# ============================================================================

def plot_transfer_matrix(all_results, save_path):
    """Plot heatmap of transfer results."""
    models = ['CNN', 'ResNet18', 'ViT']
    
    # Create subplots for each metric
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    metrics_to_plot = [
        ('r2', 'R² Score', 'RdYlGn', 0.5),
        ('pearson_r', 'Pearson r', 'RdYlGn', 0.5),
        ('spearman_rho', 'Spearman ρ', 'RdYlGn', 0.5),
        ('mae', 'MAE', 'RdYlGn_r', None)
    ]
    
    for idx, (metric_key, metric_name, cmap, center) in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]
        
        # Create matrix
        matrix = np.zeros((len(models), len(models)))
        for result in all_results:
            source_idx = models.index(result['source'])
            target_idx = models.index(result['target'])
            matrix[source_idx, target_idx] = result['metrics'][metric_key]
        
        # Plot heatmap
        if center is not None:
            sns.heatmap(matrix, annot=True, fmt='.2f', cmap=cmap,
                       xticklabels=models, yticklabels=models,
                       center=center, ax=ax, linewidths=2, linecolor='black',
                       cbar_kws={'label': metric_name})
        else:
            sns.heatmap(matrix, annot=True, fmt='.2f', cmap=cmap,
                       xticklabels=models, yticklabels=models,
                       ax=ax, linewidths=2, linecolor='black',
                       cbar_kws={'label': metric_name})
        
        ax.set_xlabel('Target Architecture', fontsize=12, fontweight='bold')
        ax.set_ylabel('Source Architecture (RF Training)', fontsize=12, fontweight='bold')
        ax.set_title(f'{metric_name} Transfer Matrix', fontsize=14, fontweight='bold')
    
    plt.suptitle('Cross-Architecture RF Transfer Analysis', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def create_latex_table(all_results, save_path):
    """Create LaTeX table of all transfer results."""
    latex_lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Cross-architecture transferability of RF surrogate models.}",
        "\\label{tab:rf_cross_architecture_full}",
        "\\begin{tabular}{l c c c c}",
        "\\hline",
        "Transfer & $R^2$ & MAE & Pearson $r$ & Spearman $\\rho$ \\\\",
        "\\hline"
    ]
    
    for result in all_results:
        source = result['source']
        target = result['target']
        m = result['metrics']
        
        latex_lines.append(
            f"{source} $\\rightarrow$ {target} & {m['r2']:.2f} & {m['mae']:.2f} & "
            f"{m['pearson_r']:.2f} & {m['spearman_rho']:.2f} \\\\"
        )
    
    latex_lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}"
    ])
    
    latex_content = "\n".join(latex_lines)
    
    with open(save_path, 'w') as f:
        f.write(latex_content)
    
    print(f"  Saved: {save_path}")


# ============================================================================
# Main Experiment
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Complete Cross-Architecture RF Transfer Analysis'
    )
    parser.add_argument('--n_train', type=int, default=300,
                       help='Number of training samples per architecture (default: 300)')
    parser.add_argument('--n_test', type=int, default=200,
                       help='Number of test samples per architecture (default: 200)')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device to use (cpu/cuda/mps)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--skip_vit', action='store_true',
                       help='Skip ViT experiments (if model not available)')
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("COMPLETE CROSS-ARCHITECTURE RF TRANSFER ANALYSIS")
    print("="*70)
    print(f"Training samples: {args.n_train}")
    print(f"Test samples: {args.n_test}")
    print(f"Device: {args.device}")
    print(f"Random seed: {args.seed}")
    print(f"Skip ViT: {args.skip_vit}")
    
    # Setup device
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    elif args.device == 'mps' and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).parent / "results" / f"full_rf_transfer_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}\n")
    
    # ========================================================================
    # Step 1: Load models and extract features
    # ========================================================================
    
    print("="*70)
    print("STEP 1: Loading Models and Extracting Features")
    print("="*70)
    
    architectures = {}
    
    # CNN
    try:
        print("\n[1/3] CNN Architecture")
        cnn_model = load_cnn_model(device)
        mnist_train = load_mnist_dataset(args.n_train, seed=args.seed)
        mnist_test = load_mnist_dataset(args.n_test, seed=args.seed + 1000)
        
        cnn_train_features, cnn_train_regrad = extract_features_and_regrad(
            cnn_model, mnist_train, 'CNN', device
        )
        cnn_test_features, cnn_test_regrad = extract_features_and_regrad(
            cnn_model, mnist_test, 'CNN', device
        )
        
        architectures['CNN'] = {
            'model': cnn_model,
            'train_features': cnn_train_features,
            'train_regrad': cnn_train_regrad,
            'test_features': cnn_test_features,
            'test_regrad': cnn_test_regrad
        }
        print("  ✓ CNN ready")
    except Exception as e:
        print(f"  ⚠️  CNN failed: {e}")
    
    # ResNet18
    try:
        print("\n[2/3] ResNet18 Architecture")
        resnet_model = load_resnet_model(device)
        cifar_train = load_cifar10_dataset(args.n_train, seed=args.seed, resize=32)
        cifar_test = load_cifar10_dataset(args.n_test, seed=args.seed + 1000, resize=32)
        
        resnet_train_features, resnet_train_regrad = extract_features_and_regrad(
            resnet_model, cifar_train, 'ResNet18', device
        )
        resnet_test_features, resnet_test_regrad = extract_features_and_regrad(
            resnet_model, cifar_test, 'ResNet18', device
        )
        
        architectures['ResNet18'] = {
            'model': resnet_model,
            'train_features': resnet_train_features,
            'train_regrad': resnet_train_regrad,
            'test_features': resnet_test_features,
            'test_regrad': resnet_test_regrad
        }
        print("  ✓ ResNet18 ready")
    except Exception as e:
        print(f"  ⚠️  ResNet18 failed: {e}")
    
    # ViT (optional)
    if not args.skip_vit:
        try:
            print("\n[3/3] ViT Architecture")
            vit_model = load_vit_model(device)
            cifar_vit_train = load_cifar10_dataset(args.n_train, seed=args.seed, resize=224)
            cifar_vit_test = load_cifar10_dataset(args.n_test, seed=args.seed + 1000, resize=224)
            
            vit_train_features, vit_train_regrad = extract_features_and_regrad(
                vit_model, cifar_vit_train, 'ViT', device
            )
            vit_test_features, vit_test_regrad = extract_features_and_regrad(
                vit_model, cifar_vit_test, 'ViT', device
            )
            
            architectures['ViT'] = {
                'model': vit_model,
                'train_features': vit_train_features,
                'train_regrad': vit_train_regrad,
                'test_features': vit_test_features,
                'test_regrad': vit_test_regrad
            }
            print("  ✓ ViT ready")
        except Exception as e:
            print(f"  ⚠️  ViT failed: {e}")
    else:
        print("\n[3/3] ViT Architecture - SKIPPED")
    
    # ========================================================================
    # Step 2: Train RF models
    # ========================================================================
    
    print("\n" + "="*70)
    print("STEP 2: Training RF Models")
    print("="*70)
    
    rf_models = {}
    for arch_name, arch_data in architectures.items():
        rf_model = train_rf_model(
            arch_data['train_features'],
            arch_data['train_regrad'],
            arch_name
        )
        rf_models[arch_name] = rf_model
    
    # ========================================================================
    # Step 3: Evaluate all transfers
    # ========================================================================
    
    print("\n" + "="*70)
    print("STEP 3: Evaluating All Transfer Scenarios")
    print("="*70)
    
    all_results = []
    
    for source_name, rf_model in rf_models.items():
        print(f"\nRF trained on {source_name}:")
        for target_name, target_data in architectures.items():
            metrics, predictions = evaluate_transfer(
                rf_model,
                source_name,
                target_data['test_features'],
                target_data['test_regrad'],
                target_name
            )
            
            all_results.append({
                'source': source_name,
                'target': target_name,
                'metrics': metrics,
                'predictions': predictions.tolist(),
                'true_regrad': target_data['test_regrad'].tolist()
            })
    
    # ========================================================================
    # Step 4: Generate visualizations and save results
    # ========================================================================
    
    print("\n" + "="*70)
    print("STEP 4: Generating Visualizations and Saving Results")
    print("="*70)
    
    # Save results JSON
    results_dict = {
        'timestamp': timestamp,
        'n_train': args.n_train,
        'n_test': args.n_test,
        'device': str(device),
        'seed': args.seed,
        'architectures': list(architectures.keys()),
        'transfers': all_results
    }
    
    with open(output_dir / "results.json", 'w') as f:
        json.dump(results_dict, f, indent=2)
    print(f"  ✓ Results saved: results.json")
    
    # Generate transfer matrix visualization
    plot_transfer_matrix(all_results, output_dir / "transfer_matrix.png")
    
    # Generate LaTeX table
    create_latex_table(all_results, output_dir / "results_table.tex")
    
    # ========================================================================
    # Final Summary
    # ========================================================================
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETE")
    print("="*70)
    print(f"\nResults saved to: {output_dir}")
    print("\nTransfer Summary:")
    print("-" * 70)
    print(f"{'Transfer':<20} {'R²':>8} {'MAE':>8} {'Pearson r':>10} {'Spearman ρ':>10}")
    print("-" * 70)
    
    for result in all_results:
        transfer = f"{result['source']} → {result['target']}"
        m = result['metrics']
        print(f"{transfer:<20} {m['r2']:>8.2f} {m['mae']:>8.2f} "
              f"{m['pearson_r']:>10.2f} {m['spearman_rho']:>10.2f}")
    
    print("\n" + "="*70)
    print("\nKey Findings:")
    
    # Analyze results
    high_corr = [r for r in all_results if r['metrics']['pearson_r'] > 0.7]
    print(f"  • High correlation transfers (Pearson r > 0.7): {len(high_corr)}/{len(all_results)}")
    
    good_r2 = [r for r in all_results if r['metrics']['r2'] > 0.5]
    print(f"  • Good R² transfers (R² > 0.5): {len(good_r2)}/{len(all_results)}")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()

