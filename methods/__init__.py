"""
Epistemic Uncertainty Methods for OOD Detection

This package implements 12 epistemic uncertainty quantification methods
from the paper "Epistemic Uncertainty Quantification For Pre-trained Neural Networks"
"""

from .base_method import BaseUncertaintyMethod
from .gradient_methods import NEGrad, UNGrad, GradNorm, ExGrad
from .perturbation_methods import PerturbX, PerturbTheta, MCAA, InsertedDropout
from .entropy_methods import Entropy, ExGradVTerm
from .bayesian_methods import LaplaceApproximation
from .regrad_enhanced import REGradEnhanced

__all__ = [
    'BaseUncertaintyMethod',
    'NEGrad',
    'UNGrad', 
    'GradNorm',
    'ExGrad',
    'PerturbX',
    'PerturbTheta',
    'MCAA',
    'InsertedDropout',
    'Entropy',
    'ExGradVTerm',
    'LaplaceApproximation',
    'REGradEnhanced',
]

