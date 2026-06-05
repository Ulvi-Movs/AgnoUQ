"""
ResNet-18 model loader for Places365 pretrained weights.

Places365: Scene recognition dataset with 365 categories.
Model pretrained on ~1.8M images from MIT CSAIL.
"""

import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path


class ResNetPlaces365(nn.Module):
    """
    ResNet-18 pretrained on Places365 dataset.
    
    The model is adapted for 32x32 images (CIFAR-10 size) for OOD detection experiments.
    Original Places365 model uses 224x224 images, but we resize to match other datasets.
    """
    
    def __init__(self, num_classes=365, pretrained_path=None):
        """
        Initialize ResNet-18 Places365 model.
        
        Args:
            num_classes: Number of output classes (365 for Places365)
            pretrained_path: Path to pretrained weights file
        """
        super(ResNetPlaces365, self).__init__()
        
        # Load standard ResNet-18 architecture
        self.model = models.resnet18(pretrained=False)
        
        # Keep original architecture (224x224 input)
        # We'll resize 32x32 images to 224x224 in the forward pass
        
        # Modify final FC layer for Places365 classes
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, num_classes)
        
        # Add resize transform for 32x32 -> 224x224
        from torchvision import transforms
        self.resize = transforms.Resize(224)
        
        # Load pretrained weights if provided
        if pretrained_path:
            self.load_pretrained(pretrained_path)
    
    def load_pretrained(self, pretrained_path):
        """
        Load pretrained Places365 weights.
        
        Args:
            pretrained_path: Path to .pth file with Places365 weights
        """
        print(f"Loading Places365 pretrained weights from {pretrained_path}")
        
        try:
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # Remove 'module.' prefix if present (from DataParallel)
            new_state_dict = {}
            for k, v in state_dict.items():
                name = k.replace('module.', '')
                new_state_dict[name] = v
            
            # Load weights (strict=True since we keep original architecture)
            self.model.load_state_dict(new_state_dict, strict=True)
            
            print("✓ Successfully loaded Places365 pretrained weights")
            
        except Exception as e:
            print(f"❌ Error loading pretrained weights: {e}")
            print("Model will use random initialization")
    
    def forward(self, x):
        """Forward pass through the model."""
        # Resize 32x32 to 224x224 if needed
        if x.shape[-1] == 32:
            x = self.resize(x)
        return self.model(x)
    
    def get_features(self, x):
        """
        Extract features before final FC layer.
        Useful for feature-based OOD detection methods.
        """
        # Forward through all layers except FC
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        
        return x


def load_places365_model(pretrained_path=None, device='cuda'):
    """
    Convenience function to load Places365 ResNet-18 model.
    
    Args:
        pretrained_path: Path to pretrained weights. If None, looks in default location.
        device: Device to load model on ('cuda' or 'cpu')
        
    Returns:
        Loaded model on specified device
    """
    # Default path
    if pretrained_path is None:
        default_path = Path(__file__).parent / "resnet18_places365.pth"
        if default_path.exists():
            pretrained_path = str(default_path)
        else:
            print(f"⚠ Pretrained weights not found at {default_path}")
            print("Run download_places365_model.py first to download weights")
            pretrained_path = None
    
    # Create model
    model = ResNetPlaces365(num_classes=365, pretrained_path=pretrained_path)
    
    # Move to device
    model = model.to(device)
    model.eval()
    
    return model


if __name__ == "__main__":
    # Test model loading
    print("Testing Places365 ResNet-18 model...")
    
    # Try to load model
    try:
        model = load_places365_model(device='cpu')
        print(f"✓ Model loaded successfully")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Test forward pass
        dummy_input = torch.randn(1, 3, 32, 32)
        output = model(dummy_input)
        print(f"✓ Forward pass successful")
        print(f"  Input shape: {dummy_input.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Output classes: {output.shape[1]} (should be 365)")
        
        # Test feature extraction
        features = model.get_features(dummy_input)
        print(f"✓ Feature extraction successful")
        print(f"  Feature shape: {features.shape}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure to run download_places365_model.py first!")

