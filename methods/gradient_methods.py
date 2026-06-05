"""
Gradient-based epistemic uncertainty methods
"""

import torch
import torch.nn.functional as F
from .base_method import BaseUncertaintyMethod


class NEGrad(BaseUncertaintyMethod):
    """
    NEGrad: Negative Expected Gradient
    Formula: ||E_{y~p(y|x,θ*)}[∇_{θ*} log p(y|x, θ*)]||
    """
    
    def get_formula(self) -> str:
        return r"$\|\mathbb{E}_{y \sim p(y|x,\theta^*)}[\nabla_{\theta^*} \log p(y|x, \theta^*)]\|$"
    
    def get_description(self) -> str:
        return "Norm of expected gradient over predicted distribution"
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute NEGrad uncertainty.
        
        Steps:
        1. Get prediction probabilities p(y|x)
        2. For each class c, compute gradient of log p(c|x) w.r.t. parameters
        3. Compute expected gradient: E_y[∇ log p(y|x)] = Σ_c p(c|x) * ∇ log p(c|x)
        4. Return L2 norm of expected gradient
        """
        model.eval()
        x.requires_grad_(False)
        
        # Get logits and probabilities
        logits = model(x)
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        
        num_classes = logits.shape[1]
        params = [p for p in model.parameters() if p.requires_grad]
        
        # Accumulate expected gradient
        expected_grad = [torch.zeros_like(p) for p in params]
        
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
            
            # Add weighted gradient to expected gradient
            for i, g in enumerate(grads):
                expected_grad[i] = expected_grad[i] + prob_c * g
        
        # Compute L2 norm of expected gradient
        grad_norm = torch.sqrt(sum((g ** 2).sum() for g in expected_grad))
        
        return grad_norm.item()


class UNGrad(BaseUncertaintyMethod):
    """
    UNGrad: Uniform Expected Gradient Norm
    Formula: E_{y~uniform}[||∇_{θ*} log p(y|x, θ*)||]
    """
    
    def get_formula(self) -> str:
        return r"$\mathbb{E}_{y \sim \text{uniform}}[\|\nabla_{\theta^*} \log p(y|x, \theta^*)\|]$"
    
    def get_description(self) -> str:
        return "Expected gradient norm under uniform distribution over classes"
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute UNGrad uncertainty.
        
        Steps:
        1. For each class c, compute ||∇ log p(c|x)||
        2. Return average over all classes (uniform weighting)
        """
        model.eval()
        x.requires_grad_(False)
        
        logits = model(x)
        log_probs = F.log_softmax(logits, dim=1)
        
        num_classes = logits.shape[1]
        params = [p for p in model.parameters() if p.requires_grad]
        
        grad_norms = []
        
        for c in range(num_classes):
            log_p_c = log_probs[0, c]
            
            # Compute gradient for class c
            grads = torch.autograd.grad(
                outputs=log_p_c,
                inputs=params,
                retain_graph=True,
                create_graph=False,
                allow_unused=False
            )
            
            # Compute L2 norm
            grad_norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
            grad_norms.append(grad_norm.item())
        
        # Return average (uniform expectation)
        return sum(grad_norms) / len(grad_norms)


class GradNorm(BaseUncertaintyMethod):
    """
    GradNorm: Gradient Norm of Uniform Log Probability
    Formula: ||∇_{θ*} E_{y~uniform}[log p(y|x, θ*)]||
    """
    
    def get_formula(self) -> str:
        return r"$\|\nabla_{\theta^*} \mathbb{E}_{y \sim \text{uniform}}[\log p(y|x, \theta^*)]\|$"
    
    def get_description(self) -> str:
        return "Gradient norm of average log probability under uniform distribution"
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute GradNorm uncertainty.
        
        Steps:
        1. Compute average log probability: (1/C) * Σ_c log p(c|x)
        2. Compute gradient of this average
        3. Return L2 norm
        """
        model.eval()
        x.requires_grad_(False)
        
        logits = model(x)
        log_probs = F.log_softmax(logits, dim=1)
        
        # Average log probability (uniform expectation)
        avg_log_prob = log_probs.mean()
        
        params = [p for p in model.parameters() if p.requires_grad]
        
        # Compute gradient of average log probability
        grads = torch.autograd.grad(
            outputs=avg_log_prob,
            inputs=params,
            create_graph=False,
            allow_unused=False
        )
        
        # Compute L2 norm
        grad_norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
        
        return grad_norm.item()


class ExGrad(BaseUncertaintyMethod):
    """
    ExGrad (Classical REGrad): Expected Gradient Norm
    Formula: E_{y~p(y|x,θ*)}[||∇_{θ*} log p(y|x, θ*)||]
    
    This is the classical REGrad baseline.
    """
    
    def get_formula(self) -> str:
        return r"$\mathbb{E}_{y \sim p(y|x,\theta^*)}[\|\nabla_{\theta^*} \log p(y|x, \theta^*)\|]$"
    
    def get_description(self) -> str:
        return "Expected gradient norm over predicted distribution (Classical REGrad)"
    
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute ExGrad uncertainty.
        
        Steps:
        1. Get prediction probabilities p(y|x)
        2. For each class c, compute ||∇ log p(c|x)||
        3. Return weighted average: Σ_c p(c|x) * ||∇ log p(c|x)||
        """
        model.eval()
        x.requires_grad_(False)
        
        logits = model(x)
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        
        num_classes = logits.shape[1]
        params = [p for p in model.parameters() if p.requires_grad]
        
        expected_grad_norm = 0.0
        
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
            
            # Compute L2 norm
            grad_norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
            
            # Add weighted norm
            expected_grad_norm += prob_c * grad_norm.item()
        
        return expected_grad_norm

