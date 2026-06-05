"""
Bayesian epistemic uncertainty methods
"""

import torch
import torch.nn.functional as F
import numpy as np
from .base_method import BaseUncertaintyMethod


class LaplaceApproximation(BaseUncertaintyMethod):
    """
    Laplace Approximation for Bayesian Neural Networks
    
    This is a simplified implementation that approximates the posterior
    using a Gaussian centered at the MAP estimate (trained parameters).
    """
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 prior_precision: float = 1.0, num_samples: int = 10):
        """
        Args:
            device: Device to run on
            prior_precision: Precision of Gaussian prior
            num_samples: Number of samples from approximate posterior
        """
        super().__init__(device)
        self.prior_precision = prior_precision
        self.num_samples = num_samples
        self.hessian_computed = False
        self.param_covariance = None
    
    def get_formula(self) -> str:
        return r"$\text{Laplace Approximation: } p(\theta|D) \approx \mathcal{N}(\theta^*, H^{-1})$"
    
    def get_description(self) -> str:
        return f"Laplace approximation with Gaussian posterior (n={self.num_samples})"
    
    def compute_hessian_diagonal(self, model: torch.nn.Module, train_loader, max_samples: int = 1000):
        """
        Compute diagonal approximation of Hessian.
        
        This is a simplified version - full Laplace would compute the full Hessian.
        We use the diagonal approximation for computational efficiency.
        """
        model.eval()
        
        # Collect gradients for Hessian diagonal approximation
        squared_grads = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                squared_grads[name] = torch.zeros_like(param)
        
        sample_count = 0
        for x, y in train_loader:
            if sample_count >= max_samples:
                break
                
            x, y = x.to(self.device), y.to(self.device)
            
            # Compute loss
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            
            # Compute gradients
            model.zero_grad()
            loss.backward()
            
            # Accumulate squared gradients (diagonal Hessian approximation)
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    squared_grads[name] += param.grad ** 2
            
            sample_count += x.shape[0]
        
        # Compute covariance (inverse of Hessian diagonal + prior)
        self.param_covariance = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                # Hessian diagonal + prior precision
                precision = squared_grads[name] / sample_count + self.prior_precision
                # Covariance is inverse of precision
                self.param_covariance[name] = 1.0 / (precision + 1e-8)
        
        self.hessian_computed = True
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute Laplace approximation uncertainty.
        
        Steps:
        1. Sample parameters from approximate posterior: θ ~ N(θ*, Σ)
        2. For each sample, compute prediction
        3. Return variance of predictions
        
        Note: Hessian must be computed first using compute_hessian_diagonal()
        """
        if not self.hessian_computed:
            # If Hessian not computed, return a default uncertainty based on entropy
            model.eval()
            with torch.no_grad():
                logits = model(x)
                probs = F.softmax(logits, dim=1)
                entropy = -(probs * torch.log(probs + 1e-10)).sum()
            return entropy.item()
        
        model.eval()
        
        # Store original parameters
        original_params = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                original_params[name] = param.data.clone()
        
        predictions = []
        
        with torch.no_grad():
            for _ in range(self.num_samples):
                # Sample from posterior
                for name, param in model.named_parameters():
                    if param.requires_grad and name in self.param_covariance:
                        # Sample: θ ~ N(θ*, σ²)
                        noise = torch.randn_like(param) * torch.sqrt(self.param_covariance[name])
                        param.data.copy_(original_params[name] + noise)
                
                # Compute prediction with sampled parameters
                logits = model(x)
                probs = F.softmax(logits, dim=1)
                predictions.append(probs.cpu().numpy())
                
                # Restore original parameters
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        param.data.copy_(original_params[name])
        
        # Compute variance across predictions
        predictions = np.array(predictions)  # [num_samples, 1, num_classes]
        variance = np.var(predictions, axis=0).sum()  # Sum variance across classes
        
        return float(variance)

