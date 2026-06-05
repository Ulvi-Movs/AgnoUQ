#!/bin/bash
# Download pre-trained model checkpoints for AgnoUQ experiments

set -e  # Exit on error

echo "================================================"
echo "Downloading Pre-trained Models for AgnoUQ"
echo "================================================"

# Create models directory if it doesn't exist
mkdir -p models

cd models

# Download ResNet-18 for CIFAR-10
echo ""
echo "Downloading ResNet-18 (CIFAR-10)..."
if [ ! -f "resnet18_cifar10_best.pth" ]; then
    wget https://huggingface.co/Kajtus/gradient-analysis-weights/resolve/main/resnet18_cifar10_best.pth
    echo "✓ Downloaded resnet18_cifar10_best.pth"
else
    echo "✓ resnet18_cifar10_best.pth already exists"
fi

# Download ResNet-56 for CIFAR-100
echo ""
echo "Downloading ResNet-56 (CIFAR-100)..."
if [ ! -f "resnet56_cifar100_best.pth" ]; then
    wget https://huggingface.co/Kajtus/gradient-analysis-weights/resolve/main/resnet56_cifar100_pretrained.pth -O resnet56_cifar100_best.pth
    echo "✓ Downloaded resnet56_cifar100_best.pth"
else
    echo "✓ resnet56_cifar100_best.pth already exists"
fi

# Download ResNet-18 for SVHN
echo ""
echo "Downloading ResNet-18 (SVHN)..."
if [ ! -f "resnet18_svhn_best.pth" ]; then
    wget https://huggingface.co/Kajtus/gradient-analysis-weights/resolve/main/resnet18_svhn_best.pth
    echo "✓ Downloaded resnet18_svhn_best.pth"
else
    echo "✓ resnet18_svhn_best.pth already exists"
fi

# Download ResNet-18 for LSUN
echo ""
echo "Downloading ResNet-18 (LSUN)..."
if [ ! -f "resnet18_lsun_best.pth" ]; then
    wget https://huggingface.co/Kajtus/gradient-analysis-weights/resolve/main/resnet18_lsun_best.pth
    echo "✓ Downloaded resnet18_lsun_best.pth"
else
    echo "✓ resnet18_lsun_best.pth already exists"
fi

# Download ResNet-18 for Places365
echo ""
echo "Downloading ResNet-18 (Places365)..."
if [ ! -f "resnet18_places365.pth" ]; then
    wget https://huggingface.co/Kajtus/gradient-analysis-weights/resolve/main/resnet18_places365.pth
    echo "✓ Downloaded resnet18_places365.pth"
else
    echo "✓ resnet18_places365.pth already exists"
fi

cd ..

echo ""
echo "================================================"
echo "✓ All models downloaded successfully!"
echo "================================================"
echo ""
echo "Models saved to: ./models/"
echo ""
echo "You can now run experiments:"
echo "  cd benchmarks"
echo "  python configurable_ood_experiment_simplified.py --id_dataset cifar10 --ood_dataset svhn"
