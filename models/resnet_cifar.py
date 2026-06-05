import torch
import torch.nn as nn
import torchvision.models as models

class ResNetCIFAR(nn.Module):
    def __init__(self):
        super(ResNetCIFAR, self).__init__()
        self.resnet = models.resnet18(weights=None)
        
        self.resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.resnet.maxpool = nn.Identity()
        
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 10)

    def forward(self, x):
        return self.resnet(x)

    def get_layers(self):
        return [
            self.resnet.layer1[-1].conv2,
            self.resnet.layer2[-1].conv2,
            self.resnet.layer3[-1].conv2,
            self.resnet.layer4[-1].conv2,
            self.resnet.fc
        ]