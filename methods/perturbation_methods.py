"""
Perturbation-based epistemic uncertainty methods
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .base_method import BaseUncertaintyMethod


def kl_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """
    Compute KL divergence KL(p||q) = Σ p log(p/q)
    
    Args:
        p: Probability distribution [batch, num_classes]
        q: Probability distribution [batch, num_classes]
        eps: Small constant for numerical stability
        
    Returns:
        KL divergence [batch]
    """
    p = p + eps
    q = q + eps
    return (p * (torch.log(p) - torch.log(q))).sum(dim=1)


class PerturbX(BaseUncertaintyMethod):
    """
    Input Perturbation Method
    Formula: E_{Δx~N(0,σ²I)}[KL(p(y|x+Δx, θ*)||p(y|x, θ*))]
    """
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 noise_std: float = 0.1, num_samples: int = 10):
        """
        Args:
            device: Device to run on
            noise_std: Standard deviation of Gaussian noise
            num_samples: Number of perturbed samples
        """
        super().__init__(device)
        self.noise_std = noise_std
        self.num_samples = num_samples
    
    def get_formula(self) -> str:
        return r"$\mathbb{E}_{\Delta x \sim \mathcal{N}(0,\sigma^2 I)}[\text{KL}(p(y|x+\Delta x, \theta^*)\|p(y|x, \theta^*))]$"
    
    def get_description(self) -> str:
        return f"Expected KL divergence under input perturbation (σ={self.noise_std}, n={self.num_samples})"
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute input perturbation uncertainty.
        
        Steps:
        1. Get original prediction p(y|x)
        2. Generate N perturbed inputs x + Δx where Δx ~ N(0, σ²I)
        3. For each perturbed input, compute KL(p(y|x+Δx)||p(y|x))
        4. Return average KL divergence
        """
        model.eval()
        
        with torch.no_grad():
            # Original prediction
            logits_orig = model(x)
            probs_orig = F.softmax(logits_orig, dim=1)
            
            kl_divs = []
            
            for _ in range(self.num_samples):
                # Add Gaussian noise
                noise = torch.randn_like(x) * self.noise_std
                x_perturbed = x + noise
                
                # Perturbed prediction
                logits_perturbed = model(x_perturbed)
                probs_perturbed = F.softmax(logits_perturbed, dim=1)
                
                # Compute KL divergence
                kl = kl_divergence(probs_perturbed, probs_orig)
                kl_divs.append(kl.item())
        
        return np.mean(kl_divs)


class PerturbTheta(BaseUncertaintyMethod):
    """
    Parameter Perturbation Method
    Formula: E_{Δθ~N(0,σ²I)}[KL(p(y|x, θ*+Δθ)||p(y|x, θ*))]
    """
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 noise_std: float = 0.01, num_samples: int = 10):
        """
        Args:
            device: Device to run on
            noise_std: Standard deviation of parameter noise
            num_samples: Number of perturbed parameter samples
        """
        super().__init__(device)
        self.noise_std = noise_std
        self.num_samples = num_samples
    
    def get_formula(self) -> str:
        return r"$\mathbb{E}_{\Delta \theta \sim \mathcal{N}(0,\sigma^2 I)}[\text{KL}(p(y|x, \theta^*+\Delta\theta)\|p(y|x, \theta^*))]$"
    
    def get_description(self) -> str:
        return f"Expected KL divergence under parameter perturbation (σ={self.noise_std}, n={self.num_samples})"
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute parameter perturbation uncertainty.
        
        Steps:
        1. Get original prediction p(y|x, θ*)
        2. For N times:
           a. Perturb parameters: θ' = θ* + Δθ where Δθ ~ N(0, σ²I)
           b. Compute prediction p(y|x, θ')
           c. Compute KL(p(y|x, θ')||p(y|x, θ*))
           d. Restore original parameters
        3. Return average KL divergence
        """
        model.eval()
        
        with torch.no_grad():
            # Original prediction
            logits_orig = model(x)
            probs_orig = F.softmax(logits_orig, dim=1)
            
            # Store original parameters
            original_params = {}
            for name, param in model.named_parameters():
                if param.requires_grad:
                    original_params[name] = param.data.clone()
            
            kl_divs = []
            
            for _ in range(self.num_samples):
                # Perturb parameters
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        noise = torch.randn_like(param) * self.noise_std
                        param.data.add_(noise)
                
                # Perturbed prediction
                logits_perturbed = model(x)
                probs_perturbed = F.softmax(logits_perturbed, dim=1)
                
                # Compute KL divergence
                kl = kl_divergence(probs_perturbed, probs_orig)
                kl_divs.append(kl.item())
                
                # Restore original parameters
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        param.data.copy_(original_params[name])
        
        return np.mean(kl_divs)


class MCAA(BaseUncertaintyMethod):
    """
    Monte Carlo with Adversarial Augmentation
    
    This is a simplified implementation. The full method from the paper
    may involve more sophisticated adversarial perturbations.
    """
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 epsilon: float = 0.05, num_samples: int = 10):
        """
        Args:
            device: Device to run on
            epsilon: Perturbation magnitude
            num_samples: Number of MC samples
        """
        super().__init__(device)
        self.epsilon = epsilon
        self.num_samples = num_samples
    
    def get_formula(self) -> str:
        return r"$\text{MC-AA: Monte Carlo with Adversarial Augmentation}$"
    
    def get_description(self) -> str:
        return f"Monte Carlo sampling with adversarial augmentation (ε={self.epsilon}, n={self.num_samples})"
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute MC-AA uncertainty.
        
        Simplified implementation:
        1. Generate adversarial-like perturbations
        2. Compute prediction variance across samples
        """
        model.eval()
        
        predictions = []
        
        with torch.no_grad():
            # Original prediction
            logits_orig = model(x)
            probs_orig = F.softmax(logits_orig, dim=1)
            predictions.append(probs_orig.cpu().numpy())
            
            # Generate perturbed samples
            for _ in range(self.num_samples - 1):
                # Random perturbation (simplified adversarial)
                perturbation = torch.randn_like(x) * self.epsilon
                x_perturbed = x + perturbation
                
                logits = model(x_perturbed)
                probs = F.softmax(logits, dim=1)
                predictions.append(probs.cpu().numpy())
        
        # Compute variance across predictions
        predictions = np.array(predictions)  # [num_samples, 1, num_classes]
        variance = np.var(predictions, axis=0).sum()  # Sum variance across classes
        
        return float(variance)


class InsertedDropout(BaseUncertaintyMethod):
    """
    Inserted Dropout Method
    
    Insert dropout layers post-training and use MC sampling for uncertainty.
    """
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 dropout_rate: float = 0.1, num_samples: int = 10):
        """
        Args:
            device: Device to run on
            dropout_rate: Dropout probability
            num_samples: Number of MC samples
        """
        super().__init__(device)
        self.dropout_rate = dropout_rate
        self.num_samples = num_samples
    
    def get_formula(self) -> str:
        return r"$\text{Inserted Dropout with MC sampling}$"
    
    def get_description(self) -> str:
        return f"MC Dropout with inserted dropout layers (p={self.dropout_rate}, n={self.num_samples})"
    
    def _enable_dropout(self, model: nn.Module):
        """Enable dropout in eval mode."""
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.train()
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute inserted dropout uncertainty.
        
        Steps:
        1. Enable dropout in eval mode
        2. Generate N stochastic forward passes
        3. Compute prediction variance
        """
        model.eval()
        self._enable_dropout(model)
        
        predictions = []
        
        with torch.no_grad():
            for _ in range(self.num_samples):
                logits = model(x)
                probs = F.softmax(logits, dim=1)
                predictions.append(probs.cpu().numpy())
        
        # Compute variance across predictions
        predictions = np.array(predictions)  # [num_samples, 1, num_classes]
        variance = np.var(predictions, axis=0).sum()  # Sum variance across classes
        
        return float(variance)

