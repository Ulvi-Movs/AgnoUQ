"""
Dataset loaders for common computer vision datasets using PyTorch.

Copyright (c) 2025 IBM Corporation
All rights reserved.
"""

from typing import Tuple
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_svhn_loaders(
    root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    download: bool = True,
    use_extra: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load SVHN (Street View House Numbers) dataset.

    Args:
        root: Directory where datasets will be downloaded/stored
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        download: Whether to download the dataset if not present
        use_extra: Whether to include extra training data (~530k additional samples)

    Returns:
        Tuple of (train_loader, test_loader)
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
        ]
    )

    train_dataset: torch.utils.data.Dataset = datasets.SVHN(
        root=root, split="train", download=download, transform=transform
    )

    if use_extra:
        extra_dataset = datasets.SVHN(
            root=root, split="extra", download=download, transform=transform
        )
        train_dataset = torch.utils.data.ConcatDataset([train_dataset, extra_dataset])

    test_dataset = datasets.SVHN(
        root=root, split="test", download=download, transform=transform
    )

    train_loader: DataLoader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader: DataLoader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, test_loader


def get_cifar10_loaders(
    root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    download: bool = True,
    augment: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load CIFAR-10 dataset (10 classes, 32x32 color images).

    Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

    Args:
        root: Directory where datasets will be downloaded/stored
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        download: Whether to download the dataset if not present
        augment: Whether to apply random crop + horizontal flip augmentation to training set

    Returns:
        Tuple of (train_loader, test_loader)
    """
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    if augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_dataset = datasets.CIFAR10(
        root=root, train=True, download=download, transform=train_transform
    )
    test_dataset = datasets.CIFAR10(
        root=root, train=False, download=download, transform=test_transform
    )

    train_loader: DataLoader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader: DataLoader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, test_loader


def get_cifar100_loaders(
    root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    download: bool = True,
    augment: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load CIFAR-100 dataset (100 fine-grained classes grouped into 20 superclasses, 32x32 color images).

    Args:
        root: Directory where datasets will be downloaded/stored
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        download: Whether to download the dataset if not present
        augment: Whether to apply random crop + horizontal flip augmentation to training set

    Returns:
        Tuple of (train_loader, test_loader)
    """
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)

    if augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_dataset = datasets.CIFAR100(
        root=root, train=True, download=download, transform=train_transform
    )
    test_dataset = datasets.CIFAR100(
        root=root, train=False, download=download, transform=test_transform
    )

    train_loader: DataLoader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader: DataLoader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, test_loader

def get_mnist_loaders(
    root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    download: bool = True,
    augment: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load MNIST dataset (10 classes, 28x28 grayscale images of handwritten digits).

    Classes: digits 0-9.

    Args:
        root: Directory where datasets will be downloaded/stored
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        download: Whether to download the dataset if not present
        augment: Whether to apply random affine transformations to training set

    Returns:
        Tuple of (train_loader, test_loader)
    """
    mean = (0.1307,)
    std = (0.3081,)

    if augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_dataset = datasets.MNIST(
        root=root, train=True, download=download, transform=train_transform
    )
    test_dataset = datasets.MNIST(
        root=root, train=False, download=download, transform=test_transform
    )

    train_loader: DataLoader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader: DataLoader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, test_loader


def get_fashion_mnist_loaders(
    root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    download: bool = True,
    augment: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load Fashion-MNIST dataset (10 classes, 28x28 grayscale images of clothing items).

    Classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.
    Commonly used as OOD dataset for MNIST-trained models.

    Args:
        root: Directory where datasets will be downloaded/stored
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        download: Whether to download the dataset if not present
        augment: Whether to apply random affine transformations to training set

    Returns:
        Tuple of (train_loader, test_loader)
    """
    mean = (0.2860,)
    std = (0.3530,)

    if augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_dataset = datasets.FashionMNIST(
        root=root, train=True, download=download, transform=train_transform
    )
    test_dataset = datasets.FashionMNIST(
        root=root, train=False, download=download, transform=test_transform
    )

    train_loader: DataLoader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader: DataLoader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, test_loader


def get_omniglot_loaders(
    root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    download: bool = True,
    background: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load Omniglot dataset (1623 character classes from 50 alphabets, 28x28 grayscale images).

    The dataset contains handwritten characters from various alphabets.
    Commonly used as OOD dataset for MNIST-trained models.

    Args:
        root: Directory where datasets will be downloaded/stored
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        download: Whether to download the dataset if not present
        background: If True, use background set (30 alphabets, 964 classes).
                   If False, use evaluation set (20 alphabets, 659 classes).

    Returns:
        Tuple of (train_loader, test_loader) - Note: Omniglot doesn't have official
        train/test split, so both loaders use the same dataset with different shuffling.
    """
    mean = (0.0692,)
    std = (0.2566,)

    transform = transforms.Compose(
        [
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    dataset = datasets.Omniglot(
        root=root, background=background, download=download, transform=transform
    )

    # Omniglot doesn't have official train/test split
    # For OOD detection, we typically just need the test set
    train_loader: DataLoader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader: DataLoader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, test_loader


def get_lsun_loaders(
    root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    download: bool = False,
    classes: str = 'test',
) -> Tuple[DataLoader, DataLoader]:
    """
    Load LSUN (Large-scale Scene Understanding) dataset.
    
    Note: LSUN is a very large dataset. For OOD detection, we typically use
    a subset of test images. The dataset must be downloaded manually from:
    https://www.yf.io/p/lsun
    
    Args:
        root: Directory where LSUN dataset is stored
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        download: Not supported for LSUN (must download manually)
        classes: Which classes to load ('test' for test set)
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    # CIFAR-10 normalization (since we're using CIFAR-10 trained model)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    
    transform = transforms.Compose([
        transforms.Resize(32),  # Resize to CIFAR-10 size
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    try:
        dataset = datasets.LSUN(
            root=root, classes=classes, transform=transform
        )
    except Exception as e:
        print(f"Error loading LSUN: {e}")
        print("LSUN must be downloaded manually from https://www.yf.io/p/lsun")
        print("For OOD detection, you can also use LSUN-resize from:")
        print("https://github.com/facebookresearch/odin")
        raise
    
    # LSUN doesn't have official train/test split for OOD detection
    # We use the same dataset for both (typically just need test)
    train_loader: DataLoader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader: DataLoader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return train_loader, test_loader

class LSUNResizeDataset(torch.utils.data.Dataset):
    """Dataset for LSUN-resize with flat image folder structure."""
    
    def __init__(self, image_dir, transform=None):
        import os
        self.image_dir = image_dir
        self.transform = transform
        # Get all image files
        self.image_files = [f for f in os.listdir(image_dir)
                          if f.endswith(('.png', '.jpg', '.jpeg'))]
        self.image_files.sort()  # Sort for reproducibility
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        import os
        from PIL import Image
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Return dummy label (0) since we only need images for OOD detection
        return image, 0


def get_lsun_resize_loaders(
    root: str = "./data/LSUN",
    batch_size: int = 64,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load LSUN-resize dataset (flat image folder format).
    
    This is the cropped/resized version of LSUN commonly used for OOD detection.
    Download from: https://www.dropbox.com/s/fhtsw1m3qxlwj6h/LSUN_resize.tar.gz
    
    Expected structure:
        root/
            test/
                0.png
                1.png
                ...
                9999.png
    
    Args:
        root: Directory where LSUN-resize is extracted (should contain 'test' folder)
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        
    Returns:
        Tuple of (train_loader, test_loader) - both point to test set
    """
    import os
    from PIL import Image
    
    # CIFAR-10 normalization (since we're using CIFAR-10 trained model)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    
    transform = transforms.Compose([
        transforms.Resize(32),  # Resize to CIFAR-10 size
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    test_path = f"{root}/test"
    
    try:
        dataset = LSUNResizeDataset(test_path, transform=transform)
        if len(dataset) == 0:
            raise ValueError(f"No images found in {test_path}")
    except Exception as e:
        print(f"Error loading LSUN-resize from {test_path}: {e}")
        print("\nExpected directory structure:")
        print(f"  {root}/")
        print(f"    test/")
        print(f"      0.png, 1.png, ..., 9999.png")
        print("\nDownload from: https://www.dropbox.com/s/fhtsw1m3qxlwj6h/LSUN_resize.tar.gz")
        raise
    
    print(f"Loaded LSUN-resize: {len(dataset)} images from {test_path}")
    
    # For OOD detection, we use the same test set for both loaders
    # Use num_workers=0 to avoid multiprocessing pickle issues
    train_loader: DataLoader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    test_loader: DataLoader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    
    return train_loader, test_loader

class Places205Dataset(torch.utils.data.Dataset):
    """Dataset for Places205/Places365 validation set."""
    
    def __init__(self, image_dir, transform=None):
        import os
        from PIL import Image
        self.image_dir = image_dir
        self.transform = transform
        
        # Get all image files
        self.image_files = [f for f in os.listdir(image_dir)
                          if f.endswith(('.jpg', '.jpeg', '.JPEG'))]
        self.image_files.sort()  # Sort for reproducibility
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        import os
        from PIL import Image
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Return dummy label (0) since we only need images for OOD detection
        return image, 0


def get_places205_loaders(
    root: str = "./data/Places205",
    batch_size: int = 64,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load Places205 validation set (or Places365 val if available).
    
    This is used as ID test set for Places365 pretrained model.
    Download from: http://data.csail.mit.edu/places/places365/val_256.tar
    
    Expected structure:
        root/
            val_256/
                Places365_val_00000001.jpg
                Places365_val_00000002.jpg
                ...
    
    Args:
        root: Directory where Places205/365 is extracted
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        
    Returns:
        Tuple of (train_loader, test_loader) - both point to val set
    """
    import os
    from PIL import Image
    
    # CIFAR-10 normalization (for compatibility with other datasets)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    
    transform = transforms.Compose([
        transforms.Resize(32),  # Resize to CIFAR-10 size
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    val_path = f"{root}/val_256"
    
    try:
        dataset = Places205Dataset(val_path, transform=transform)
        if len(dataset) == 0:
            raise ValueError(f"No images found in {val_path}")
    except Exception as e:
        print(f"Error loading Places205 from {val_path}: {e}")
        print("\nExpected directory structure:")
        print(f"  {root}/")
        print(f"    val_256/")
        print(f"      Places365_val_00000001.jpg")
        print(f"      Places365_val_00000002.jpg")
        print(f"      ...")
        print("\nDownload from: http://data.csail.mit.edu/places/places365/val_256.tar")
        print("Or run: python RESNET_PLACES365/download_places205.py")
        raise
    
    print(f"Loaded Places205/365: {len(dataset)} images from {val_path}")
    
    # For OOD detection, we use the same val set for both loaders
    train_loader: DataLoader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader: DataLoader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return train_loader, test_loader




