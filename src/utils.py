"""
Utility functions for computer vision tasks.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


def plot_training_history(history):
    """
    Plot training and validation metrics.
    
    Parameters
    ----------
    history : dict
        Training history with loss and accuracy
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss')
    if 'val_loss' in history and history['val_loss']:
        axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Train Accuracy')
    if 'val_acc' in history and history['val_acc']:
        axes[1].plot(history['val_acc'], label='Val Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, class_names=None):
    """
    Plot confusion matrix.
    
    Parameters
    ----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    class_names : list, optional
        Class names for labels
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    return plt.gcf()


def get_predictions(model, data_loader, device='cuda'):
    """
    Get predictions for entire dataset.
    
    Parameters
    ----------
    model : nn.Module
        Trained model
    data_loader : DataLoader
        Data loader
    device : str
        Device to use
    
    Returns
    -------
    all_preds : np.ndarray
        Predictions
    all_labels : np.ndarray
        True labels
    all_probs : np.ndarray
        Class probabilities
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def visualize_predictions(images, labels, predictions, class_names, n=16):
    """
    Visualize model predictions.
    
    Parameters
    ----------
    images : torch.Tensor
        Batch of images
    labels : torch.Tensor
        True labels
    predictions : torch.Tensor
        Predicted labels
    class_names : list
        Class names
    n : int
        Number of images to show
    """
    images = images[:n]
    labels = labels[:n]
    predictions = predictions[:n]
    
    # Denormalize images
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    images = images * std + mean
    images = torch.clamp(images, 0, 1)
    
    rows = int(np.ceil(n / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(16, rows * 4))
    axes = axes.flatten()
    
    for i in range(n):
        img = images[i].permute(1, 2, 0).cpu().numpy()
        axes[i].imshow(img)
        
        true_label = class_names[labels[i]] if class_names else labels[i]
        pred_label = class_names[predictions[i]] if class_names else predictions[i]
        
        color = 'green' if labels[i] == predictions[i] else 'red'
        axes[i].set_title(f'True: {true_label}\nPred: {pred_label}', color=color)
        axes[i].axis('off')
    
    # Hide extra subplots
    for i in range(n, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    return fig


def compute_class_metrics(y_true, y_pred, class_names=None):
    """
    Compute per-class metrics.
    
    Parameters
    ----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    class_names : list, optional
        Class names
    
    Returns
    -------
    report : str
        Classification report
    """
    return classification_report(y_true, y_pred, target_names=class_names)


def save_checkpoint(model, optimizer, epoch, best_acc, path):
    """
    Save training checkpoint.
    
    Parameters
    ----------
    model : nn.Module
        Model to save
    optimizer : Optimizer
        Optimizer state
    epoch : int
        Current epoch
    best_acc : float
        Best validation accuracy
    path : str
        Save path
    """
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc
    }, path)


def load_checkpoint(model, optimizer, path, device='cuda'):
    """
    Load training checkpoint.
    
    Parameters
    ----------
    model : nn.Module
        Model to load weights into
    optimizer : Optimizer
        Optimizer to load state into
    path : str
        Checkpoint path
    device : str
        Device to map tensors to
    
    Returns
    -------
    epoch : int
        Epoch of checkpoint
    best_acc : float
        Best accuracy at checkpoint
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['epoch'], checkpoint['best_acc']
