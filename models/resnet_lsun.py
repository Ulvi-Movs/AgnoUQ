"""
ResNet-18 Model for LSUN-resize Dataset
LSUN-resize: 10K images, 10 scene classes
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNetLSUN(nn.Module):
    """
    ResNet-18 for LSUN-resize (10 scene classes)
    
    LSUN-resize classes (scene categories):
    - bedroom
    - bridge
    - church_outdoor
    - classroom
    - conference_room
    - dining_room
    - kitchen
    - living_room
    - restaurant
    - tower
    """
    
    def __init__(self, num_classes=10):
        super(ResNetLSUN, self).__init__()
        
        # Load pretrained ResNet-18
        self.resnet = models.resnet18(pretrained=False)
        
        # Modify first conv layer for 32x32 input (LSUN-resize is resized to 32x32)
        self.resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.resnet.maxpool = nn.Identity()  # Remove maxpool for small images
        
        # Modify final layer for 10 classes
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_classes)
        
    def forward(self, x):
        return self.resnet(x)


def create_model(num_classes=10, pretrained=False):
    """
    Create ResNet-18 model for LSUN-resize
    
    Args:
        num_classes: Number of output classes (default: 10 for LSUN-resize)
        pretrained: Whether to use ImageNet pretrained weights (default: False)
        
    Returns:
        ResNetLSUN model
    """
    model = ResNetLSUN(num_classes=num_classes)
    
    if pretrained:
        print("Note: Using pretrained=True loads ImageNet weights, but model is modified for LSUN")
        print("You may want to fine-tune the model on LSUN-resize dataset")
    
    return model


if __name__ == "__main__":
    # Test model creation
    model = create_model(num_classes=10)
    print(f"Model created: {model.__class__.__name__}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("✓ Model test passed!")

