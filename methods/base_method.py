"""
Base class for epistemic uncertainty methods
"""

from abc import ABC, abstractmethod
import time
import torch
import numpy as np
from typing import Dict, Any
from torch.utils.data import DataLoader
from tqdm import tqdm


class BaseUncertaintyMethod(ABC):
    """
    Abstract base class for epistemic uncertainty quantification methods.
    
    All methods must implement compute_uncertainty_single() for a single sample.
    """
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the uncertainty method.
        
        Args:
            device: Device to run computations on
        """
        self.device = device
        self.name = self.__class__.__name__
        
    @abstractmethod
    def compute_uncertainty_single(self, model: torch.nn.Module, x: torch.Tensor) -> float:
        """
        Compute uncertainty for a single sample.
        
        Args:
            model: Neural network model
            x: Input tensor of shape [1, ...]
            
        Returns:
            Uncertainty score (scalar)
        """
        pass
    
    def get_formula(self) -> str:
        """
        Get the mathematical formula for this method.
        
        Returns:
            LaTeX-formatted formula string
        """
        return "Not specified"
    
    def get_description(self) -> str:
        """
        Get a brief description of the method.
        
        Returns:
            Description string
        """
        return "No description available"
    
    def compute_uncertainty_batch(
        self,
        model: torch.nn.Module,
        dataloader: DataLoader,
        max_samples: int = None,
        random_subsample: bool = True
    ) -> tuple[np.ndarray, float]:
        """
        Compute uncertainty for a batch of samples.
        
        Args:
            model: Neural network model
            dataloader: DataLoader with samples
            max_samples: Maximum number of samples to process (None = all)
            random_subsample: If True, randomly subsample max_samples (seed-dependent)
                            If False, take first max_samples (deterministic)
            
        Returns:
            uncertainties: Array of uncertainty scores
            time_per_sample: Average time per sample in milliseconds
        """
        model.eval()
        
        # Collect all samples first
        all_samples = []
        for x, _ in dataloader:
            all_samples.append(x)
        
        if len(all_samples) == 0:
            return np.array([]), 0.0
            
        all_samples = torch.cat(all_samples, dim=0)
        
        # Apply sampling strategy
        if max_samples is not None:
            total_samples = all_samples.shape[0]
            if max_samples < total_samples:
                if random_subsample:
                    # Random subsampling (seed-dependent for reproducibility)
                    indices = np.random.choice(total_samples, max_samples, replace=False)
                    all_samples = all_samples[indices]
                else:
                    # Deterministic: take first max_samples
                    all_samples = all_samples[:max_samples]
        
        # Compute uncertainties
        uncertainties = []
        start_time = time.time()
        
        total = all_samples.shape[0]
        # Use tqdm for progress bar
        for i in tqdm(range(total), desc=f"  {self.name}", unit="sample", ncols=100):
            x_single = all_samples[i:i+1].to(self.device)
            
            # Compute uncertainty (may require gradients internally)
            uncertainty = self.compute_uncertainty_single(model, x_single)
            uncertainties.append(uncertainty)
        
        end_time = time.time()
        total_time = (end_time - start_time) * 1000  # Convert to milliseconds
        time_per_sample = total_time / len(uncertainties) if len(uncertainties) > 0 else 0
        
        return np.array(uncertainties), time_per_sample
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get metadata about this method.
        
        Returns:
            Dictionary with method information
        """
        return {
            'name': self.name,
            'formula': self.get_formula(),
            'description': self.get_description(),
            'device': self.device
        }

