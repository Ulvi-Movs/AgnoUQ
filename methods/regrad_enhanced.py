"""
REGrad Enhanced Method (Paper's Proposed Method)

REGrad* = Classical REGrad + Layer-Selective + Perturbation Smoothing
"""

import torch
import torch.nn.functional as F
import numpy as np
from .base_method import BaseUncertaintyMethod


class REGradEnhanced(BaseUncertaintyMethod):
    """
    REGrad* (Paper's Method): Enhanced REGrad with layer-selective gradients and perturbation smoothing
    
    Formula: U_REGrad(x) = Σ_c √p(c|x) · ||∂log p(c|x)/∂θ||²
    
    Enhancements:
    1. Layer-selective: Only compute gradients for selected layers
    2. Perturbation smoothing: Average gradients over perturbed inputs
    """
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 layer_selective: bool = True,
                 use_perturbation: bool = True,
                 noise_std: float = 0.05,
                 num_perturbations: int = 5,
                 lambda_exp: float = 0.1):
        """
        Args:
            device: Device to run on
            layer_selective: Whether to use only selected layers
            use_perturbation: Whether to use perturbation smoothing
            noise_std: Standard deviation for input perturbations
            num_perturbations: Number of perturbed samples for smoothing
            lambda_exp: Lambda for exponential layer weighting (al = exp(λ*l))
        """
        super().__init__(device)
        self.layer_selective = layer_selective
        self.use_perturbation = use_perturbation
        self.noise_std = noise_std
        self.num_perturbations = num_perturbations
        self.lambda_exp = lambda_exp
        self.selected_layers = []
        self.layer_weights = []
        self._layers_initialized = False
    
    def get_formula(self) -> str:
        return r"$\sum_{c=1}^{C} \sqrt{p(y=c|x, \theta^*)} \cdot \|\frac{\partial \log p(y=c|x, \theta^*)}{\partial \theta^*}\|_2^2$ + smoothing"
    
    def get_description(self) -> str:
        desc = "REGrad* (Enhanced): Classical REGrad"
        if self.layer_selective:
            desc += " + layer-selective"
        if self.use_perturbation:
            desc += f" + perturbation smoothing (σ={self.noise_std}, n={self.num_perturbations})"
        return desc
    
    def select_layers(self, model: torch.nn.Module):
        """
        Select important layers for gradient computation with exponential weighting.
        
        Paper Eq. 12: al = exp(λ*l) where l is layer depth
        Deeper layers get exponentially higher weights.
        """
        if self._layers_initialized:
            return
        
        self.selected_layers = []
        self.layer_weights = []
        
        # Collect all layers with their depth
        all_layers = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                # Estimate layer depth from name
                # For ResNet: layer1 < layer2 < layer3 < layer4 < fc
                depth = 0
                if 'layer1' in name:
                    depth = 1
                elif 'layer2' in name:
                    depth = 2
                elif 'layer3' in name:
                    depth = 3
                elif 'layer4' in name:
                    depth = 4
                elif 'fc' in name or 'classifier' in name:
                    depth = 5
                
                all_layers.append((name, param, depth))
        
        if self.layer_selective:
            # Select only deeper layers (layer3, layer4, fc)
            selected = [(name, param, depth) for name, param, depth in all_layers
                       if depth >= 3]
            if len(selected) == 0:
                selected = all_layers  # Fallback to all layers
        else:
            selected = all_layers
        
        # Compute exponential weights: al = exp(λ*l)
        for name, param, depth in selected:
            weight = np.exp(self.lambda_exp * depth)
            self.selected_layers.append((name, param))
            self.layer_weights.append(weight)
        
        # Normalize weights to sum to 1 (optional, for numerical stability)
        if len(self.layer_weights) > 0:
            total_weight = sum(self.layer_weights)
            self.layer_weights = [w / total_weight for w in self.layer_weights]
        
        self._layers_initialized = True
    
    def compute_regrad_single_input(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute REGrad with exponential layer weighting for a single input.
        
        Formula: Σ_c √p(c|x) · Σ_l al·||∇_θl log p(c|x)||²
        where al = exp(λ*l) is the exponential weight for layer l
        """
        model.eval()
        x.requires_grad_(False)
        
        # Get logits and probabilities
        logits = model(x)
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        
        num_classes = logits.shape[1]
        
        # Select parameters and weights
        if self.layer_selective:
            self.select_layers(model)
            params = [param for _, param in self.selected_layers]
            weights = self.layer_weights
        else:
            self.select_layers(model)  # Still need to compute weights
            params = [param for _, param in self.selected_layers]
            weights = self.layer_weights
        
        # Compute REGrad score with layer weighting
        score = 0.0
        
        for c in range(num_classes):
            log_p_c = log_probs[0, c]
            prob_c = probs[0, c].item()
            
            # Compute gradient for class c
            grads = torch.autograd.grad(
                outputs=log_p_c,
                inputs=params,
                retain_graph=True,
                create_graph=False,
                allow_unused=False
            )
            
            # Compute weighted squared L2 norm: Σ_l al·||∇_θl||²
            weighted_grad_norm_sq = 0.0
            for grad, weight in zip(grads, weights):
                layer_grad_norm_sq = (grad ** 2).sum().item()
                weighted_grad_norm_sq += weight * layer_grad_norm_sq
            
            # Add class-weighted contribution: √p(c|x) · weighted_norm
            score += np.sqrt(prob_c) * weighted_grad_norm_sq
        
        return score
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute REGrad* uncertainty with enhancements.
        
        If perturbation smoothing is enabled:
        1. Generate N perturbed inputs: x₀, x₁, ..., x_N
        2. Compute REGrad for each
        3. Return average
        
        Otherwise, just compute classical REGrad.
        """
        if not self.use_perturbation:
            return self.compute_regrad_single_input(model, x)
        
        # Perturbation smoothing
        scores = []
        
        # Original input
        scores.append(self.compute_regrad_single_input(model, x))
        
        # Perturbed inputs
        for _ in range(self.num_perturbations):
            noise = torch.randn_like(x) * self.noise_std
            x_perturbed = x + noise
            scores.append(self.compute_regrad_single_input(model, x_perturbed))
        
        # Return average score
        return float(np.mean(scores))

