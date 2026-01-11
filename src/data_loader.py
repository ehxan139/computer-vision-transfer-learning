"""
Data Loading and Augmentation

Image data loading with augmentation for transfer learning.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os


class ImageDataset(Dataset):
    """
    Custom image dataset.
    
    Parameters
    ----------
    image_paths : list
        List of image file paths
    labels : list
        Corresponding labels
    transform : callable, optional
        Transform to apply to images
    """
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(image_size=224, augment=True):
    """
    Get image transforms for training and validation.
    
    Parameters
    ----------
    image_size : int
        Target image size
    augment : bool
        Whether to apply data augmentation
    
    Returns
    -------
    train_transform : transforms.Compose
        Training transforms
    val_transform : transforms.Compose
        Validation transforms
    """
    # Normalization for pre-trained models (ImageNet stats)
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            normalize
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize
        ])
    
    val_transform = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize
    ])
    
    return train_transform, val_transform


def create_data_loaders(train_data, val_data, test_data=None,
                        batch_size=32, num_workers=4, image_size=224):
    """
    Create data loaders for training, validation, and testing.
    
    Parameters
    ----------
    train_data : tuple
        (image_paths, labels) for training
    val_data : tuple
        (image_paths, labels) for validation
    test_data : tuple, optional
        (image_paths, labels) for testing
    batch_size : int
        Batch size
    num_workers : int
        Number of data loading workers
    image_size : int
        Target image size
    
    Returns
    -------
    loaders : dict
        Dictionary with train, val, and optionally test loaders
    """
    train_transform, val_transform = get_transforms(image_size, augment=True)
    
    # Create datasets
    train_dataset = ImageDataset(train_data[0], train_data[1], train_transform)
    val_dataset = ImageDataset(val_data[0], val_data[1], val_transform)
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    loaders = {
        'train': train_loader,
        'val': val_loader
    }
    
    if test_data is not None:
        test_dataset = ImageDataset(test_data[0], test_data[1], val_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        loaders['test'] = test_loader
    
    return loaders


class MixUpAugmentation:
    """
    MixUp data augmentation.
    
    Mixes two images and their labels with a random weight.
    """
    
    def __init__(self, alpha=0.2):
        self.alpha = alpha
    
    def __call__(self, images, labels):
        """
        Apply MixUp to batch.
        
        Parameters
        ----------
        images : torch.Tensor
            Batch of images
        labels : torch.Tensor
            Batch of labels
        
        Returns
        -------
        mixed_images : torch.Tensor
            Mixed images
        labels_a : torch.Tensor
            First set of labels
        labels_b : torch.Tensor
            Second set of labels
        lam : float
            Mixing coefficient
        """
        if self.alpha > 0:
            lam = torch.distributions.Beta(self.alpha, self.alpha).sample().item()
        else:
            lam = 1.0
        
        batch_size = images.size(0)
        index = torch.randperm(batch_size).to(images.device)
        
        mixed_images = lam * images + (1 - lam) * images[index]
        labels_a, labels_b = labels, labels[index]
        
        return mixed_images, labels_a, labels_b, lam
