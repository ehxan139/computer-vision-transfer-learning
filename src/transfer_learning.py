"""
Transfer Learning Framework

Core class for transfer learning with pre-trained models.
Supports fine-tuning, feature extraction, and progressive unfreezing.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import copy


class TransferLearner:
    """
    Transfer learning framework for image classification.
    
    Parameters
    ----------
    model : nn.Module
        Pre-trained PyTorch model
    device : str
        Device to use ('cuda' or 'cpu')
    mixed_precision : bool, default=True
        Use mixed precision training (FP16)
    """
    
    def __init__(self, model, device='cuda', mixed_precision=True):
        self.model = model.to(device)
        self.device = device
        self.mixed_precision = mixed_precision and torch.cuda.is_available()
        self.scaler = GradScaler() if self.mixed_precision else None
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        self.best_model_state = None
        self.best_val_acc = 0.0
        
    def freeze_backbone(self):
        """Freeze all layers except the final classifier."""
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Unfreeze classifier (last layer)
        if hasattr(self.model, 'fc'):  # ResNet
            for param in self.model.fc.parameters():
                param.requires_grad = True
        elif hasattr(self.model, 'classifier'):  # EfficientNet, VGG
            for param in self.model.classifier.parameters():
                param.requires_grad = True
        elif hasattr(self.model, 'head'):  # ViT
            for param in self.model.head.parameters():
                param.requires_grad = True
    
    def unfreeze_all(self):
        """Unfreeze all model parameters."""
        for param in self.model.parameters():
            param.requires_grad = True
    
    def unfreeze_top_n_layers(self, n=10):
        """
        Unfreeze top n layers for gradual fine-tuning.
        
        Parameters
        ----------
        n : int
            Number of layers to unfreeze from the end
        """
        # Get all layers
        layers = list(self.model.children())
        
        # Freeze all first
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Unfreeze top n layers
        for layer in layers[-n:]:
            for param in layer.parameters():
                param.requires_grad = True
    
    def fit(self, train_loader, val_loader=None, epochs=10, lr=0.001,
            optimizer_type='adam', scheduler_type='cosine', 
            freeze_backbone=False, early_stopping_patience=None):
        """
        Train the model using transfer learning.
        
        Parameters
        ----------
        train_loader : DataLoader
            Training data loader
        val_loader : DataLoader, optional
            Validation data loader
        epochs : int
            Number of training epochs
        lr : float
            Learning rate
        optimizer_type : str
            Optimizer: 'adam', 'adamw', or 'sgd'
        scheduler_type : str
            LR scheduler: 'cosine', 'step', or 'plateau'
        freeze_backbone : bool
            Whether to freeze backbone initially
        early_stopping_patience : int, optional
            Stop if no improvement for n epochs
        
        Returns
        -------
        history : dict
            Training history
        """
        if freeze_backbone:
            self.freeze_backbone()
        
        # Setup optimizer
        if optimizer_type == 'adam':
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr)
        elif optimizer_type == 'adamw':
            optimizer = optim.AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr)
        elif optimizer_type == 'sgd':
            optimizer = optim.SGD(filter(lambda p: p.requires_grad, self.model.parameters()), 
                                 lr=lr, momentum=0.9, weight_decay=1e-4)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
        
        # Setup scheduler
        if scheduler_type == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        elif scheduler_type == 'step':
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=epochs//3, gamma=0.1)
        elif scheduler_type == 'plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3)
        else:
            scheduler = None
        
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        patience_counter = 0
        
        for epoch in range(epochs):
            # Train
            train_loss, train_acc = self._train_epoch(train_loader, optimizer, criterion)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            
            # Validate
            if val_loader is not None:
                val_loss, val_acc = self._validate_epoch(val_loader, criterion)
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_acc)
                
                # Save best model
                if val_acc > self.best_val_acc:
                    self.best_val_acc = val_acc
                    self.best_model_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%} - "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%} - "
                      f"LR: {optimizer.param_groups[0]['lr']:.6f}")
                
                # Early stopping
                if early_stopping_patience and patience_counter >= early_stopping_patience:
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break
            else:
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}")
            
            # Update scheduler
            if scheduler is not None:
                if scheduler_type == 'plateau' and val_loader is not None:
                    scheduler.step(val_acc)
                elif scheduler_type != 'plateau':
                    scheduler.step()
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        return self.history
    
    def _train_epoch(self, loader, optimizer, criterion):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in tqdm(loader, desc='Training', leave=False):
            images, labels = images.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            
            if self.mixed_precision:
                with autocast():
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        return total_loss / len(loader), correct / total
    
    def _validate_epoch(self, loader, criterion):
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(loader, desc='Validation', leave=False):
                images, labels = images.to(self.device), labels.to(self.device)
                
                if self.mixed_precision:
                    with autocast():
                        outputs = self.model(images)
                        loss = criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        return total_loss / len(loader), correct / total
    
    def evaluate(self, test_loader):
        """
        Evaluate model on test set.
        
        Returns
        -------
        metrics : dict
            Test accuracy and loss
        """
        criterion = nn.CrossEntropyLoss()
        loss, accuracy = self._validate_epoch(test_loader, criterion)
        
        return {
            'loss': loss,
            'accuracy': accuracy
        }
    
    def predict(self, images):
        """
        Make predictions on images.
        
        Parameters
        ----------
        images : torch.Tensor
            Batch of images
        
        Returns
        -------
        predictions : np.ndarray
            Predicted class indices
        probabilities : np.ndarray
            Class probabilities
        """
        self.model.eval()
        
        with torch.no_grad():
            images = images.to(self.device)
            
            if self.mixed_precision:
                with autocast():
                    outputs = self.model(images)
            else:
                outputs = self.model(images)
            
            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)
        
        return predictions.cpu().numpy(), probabilities.cpu().numpy()
    
    def save_model(self, path):
        """Save model weights."""
        torch.save(self.model.state_dict(), path)
    
    def load_model(self, path):
        """Load model weights."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
