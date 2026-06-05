"""
Entropy-based epistemic uncertainty methods
"""

import torch
import torch.nn.functional as F
import numpy as np
from .base_method import BaseUncertaintyMethod


class Entropy(BaseUncertaintyMethod):
    """
    Predictive Entropy
    Formula: -Σ p(y|x) log p(y|x)
    """
    
    def get_formula(self) -> str:
        return r"$-\sum_{y} p(y|x, \theta^*) \log p(y|x, \theta^*)$"
    
    def get_description(self) -> str:
        return "Predictive entropy of the model's output distribution"
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute predictive entropy.
        
        Steps:
        1. Get prediction probabilities p(y|x)
        2. Compute entropy: -Σ p(y|x) log p(y|x)
        """
        model.eval()
        
        with torch.no_grad():
            logits = model(x)
            log_probs = F.log_softmax(logits, dim=1)
            probs = torch.exp(log_probs)
            
            # Compute entropy: -Σ p log p
            entropy = -(probs * log_probs).sum(dim=1)
            
        return entropy.item()


class ExGradVTerm(BaseUncertaintyMethod):
    """
    ExGrad V Term: Deviation from Uniform Distribution
    Formula: Σ_c |p(y=c|x, θ*) - 1/C|
    """
    
    def get_formula(self) -> str:
        return r"$\sum_{c} |p(y=c|x, \theta^*) - \frac{1}{C}|$"
    
    def get_description(self) -> str:
        return "Sum of absolute deviations from uniform distribution"
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute ExGrad V Term uncertainty.
        
        Steps:
        1. Get prediction probabilities p(y|x)
        2. Compute deviation from uniform: Σ |p(c|x) - 1/C|
        """
        model.eval()
        
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1)
            
            num_classes = logits.shape[1]
            uniform_prob = 1.0 / num_classes
            
            # Compute sum of absolute deviations
            deviations = torch.abs(probs - uniform_prob).sum(dim=1)
            
        return deviations.item()

