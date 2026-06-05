import torch
import torch.nn as nn
import torchvision.models as models

class ResNetSVHN(nn.Module):
    """ResNet-18 adapted for SVHN (10 classes, 32x32 images)"""
    
    def __init__(self):
        super(ResNetSVHN, self).__init__()
        self.resnet = models.resnet18(weights=None)
        
        # Adapt first conv layer for 32x32 images (same as CIFAR-10)
        self.resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.resnet.maxpool = nn.Identity()
        
        # Output layer for 10 classes (SVHN has digits 0-9)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 10)

    def forward(self, x):
        return self.resnet(x)

    def get_layers(self):
        """Get important layers for gradient analysis"""
        return [
            self.resnet.layer1[-1].conv2,
            self.resnet.layer2[-1].conv2,
            self.resnet.layer3[-1].conv2,
            self.resnet.layer4[-1].conv2,
            self.resnet.fc
        ]

