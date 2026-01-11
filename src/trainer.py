"""
Advanced Training Utilities

Enhanced training features including progressive unfreezing,
discriminative learning rates, and advanced augmentation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from collections import defaultdict


class AdvancedTrainer:
    """
    Advanced training utilities for transfer learning.
    
    Features:
    - Progressive layer unfreezing
    - Discriminative learning rates
    - Mixed precision training
    - Learning rate finder
    - Gradual unfreezing schedule
    """
    
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.scaler = GradScaler()
        self.history = defaultdict(list)
        
    def freeze_backbone(self):
        """Freeze all layers except classifier."""
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Unfreeze classifier
        if hasattr(self.model, 'fc'):
            for param in self.model.fc.parameters():
                param.requires_grad = True
        elif hasattr(self.model, 'classifier'):
            for param in self.model.classifier.parameters():
                param.requires_grad = True
        elif hasattr(self.model, 'head'):
            for param in self.model.head.parameters():
                param.requires_grad = True
    
    def unfreeze_layers(self, n_layers=None):
        """Unfreeze top n layers."""
        layers = list(self.model.children())
        
        if n_layers is None:
            n_layers = len(layers)
        
        for layer in layers[-n_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
    
    def unfreeze_all(self):
        """Unfreeze all layers."""
        for param in self.model.parameters():
            param.requires_grad = True
    
    def get_layer_groups(self, n_groups=3):
        """
        Split model into layer groups for discriminative learning rates.
        
        Parameters
        ----------
        n_groups : int
            Number of layer groups
        
        Returns
        -------
        groups : list
            List of parameter groups
        """
        layers = list(self.model.children())
        n_layers = len(layers)
        group_size = n_layers // n_groups
        
        groups = []
        for i in range(n_groups):
            start_idx = i * group_size
            end_idx = (i + 1) * group_size if i < n_groups - 1 else n_layers
            
            group_params = []
            for layer in layers[start_idx:end_idx]:
                group_params.extend([p for p in layer.parameters() if p.requires_grad])
            
            if group_params:
                groups.append(group_params)
        
        return groups
    
    def fit_discriminative_lr(self, train_loader, val_loader, epochs,
                             base_lr=0.001, lr_multiplier=0.1):
        """
        Train with discriminative learning rates.
        
        Lower layers get smaller learning rates than higher layers.
        
        Parameters
        ----------
        train_loader : DataLoader
            Training data
        val_loader : DataLoader
            Validation data
        epochs : int
            Number of epochs
        base_lr : float
            Base learning rate for top layers
        lr_multiplier : float
            LR multiplier for lower layers
        """
        # Get layer groups
        layer_groups = self.get_layer_groups(n_groups=3)
        
        # Create parameter groups with different LRs
        param_groups = []
        for i, group in enumerate(layer_groups):
            # Lower layers get smaller LR
            lr = base_lr * (lr_multiplier ** (len(layer_groups) - i - 1))
            param_groups.append({'params': group, 'lr': lr})
        
        optimizer = optim.Adam(param_groups)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            train_loss, train_acc = self._train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc = self._validate_epoch(val_loader, criterion)
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train: {train_loss:.4f}/{train_acc:.2%} - "
                  f"Val: {val_loss:.4f}/{val_acc:.2%}")
            
            scheduler.step()
    
    def progressive_unfreezing(self, train_loader, val_loader, 
                              stages=[(5, 0.01, True), (5, 0.001, False), (10, 0.0001, False)]):
        """
        Progressive unfreezing training schedule.
        
        Parameters
        ----------
        train_loader : DataLoader
            Training data
        val_loader : DataLoader
            Validation data
        stages : list of tuples
            Each tuple: (epochs, learning_rate, freeze_backbone)
        """
        for stage_idx, (epochs, lr, freeze) in enumerate(stages):
            print(f"\n{'='*60}")
            print(f"STAGE {stage_idx + 1}: {epochs} epochs, LR={lr}, Freeze={freeze}")
            print('='*60)
            
            if freeze:
                self.freeze_backbone()
            elif stage_idx == 1:
                # Unfreeze top half
                self.unfreeze_layers(n_layers=len(list(self.model.children())) // 2)
            else:
                # Unfreeze all
                self.unfreeze_all()
            
            self.fit(train_loader, val_loader, epochs=epochs, lr=lr)
    
    def fit(self, train_loader, val_loader, epochs, lr=0.001):
        """Simple fit method."""
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            train_loss, train_acc = self._train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc = self._validate_epoch(val_loader, criterion)
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train: {train_loss:.4f}/{train_acc:.2%} - "
                  f"Val: {val_loss:.4f}/{val_acc:.2%}")
            
            scheduler.step()
    
    def _train_epoch(self, loader, optimizer, criterion):
        """Train one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            
            with autocast():
                outputs = self.model(images)
                loss = criterion(outputs, labels)
            
            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        return total_loss / len(loader), correct / total
    
    def _validate_epoch(self, loader, criterion):
        """Validate one epoch."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                with autocast():
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        return total_loss / len(loader), correct / total
    
    def find_lr(self, train_loader, start_lr=1e-7, end_lr=10, num_iter=100):
        """
        Find optimal learning rate using LR range test.
        
        Parameters
        ----------
        train_loader : DataLoader
            Training data
        start_lr : float
            Starting learning rate
        end_lr : float
            Ending learning rate
        num_iter : int
            Number of iterations
        
        Returns
        -------
        lrs : list
            Learning rates tested
        losses : list
            Corresponding losses
        """
        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=start_lr)
        criterion = nn.CrossEntropyLoss()
        
        lr_mult = (end_lr / start_lr) ** (1 / num_iter)
        
        lrs = []
        losses = []
        best_loss = float('inf')
        
        for i, (images, labels) in enumerate(train_loader):
            if i >= num_iter:
                break
            
            images, labels = images.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # Record
            lr = optimizer.param_groups[0]['lr']
            lrs.append(lr)
            losses.append(loss.item())
            
            # Stop if loss explodes
            if loss.item() > 4 * best_loss or torch.isnan(loss):
                break
            
            if loss.item() < best_loss:
                best_loss = loss.item()
            
            # Update LR
            for param_group in optimizer.param_groups:
                param_group['lr'] *= lr_mult
        
        return lrs, losses
