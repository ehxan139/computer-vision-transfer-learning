"""
Pre-trained Model Architectures

Load and configure pre-trained models for transfer learning.
Supports ResNet, EfficientNet, ViT, and MobileNet.
"""

import torch
import torch.nn as nn
import torchvision.models as models
try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


def get_model(model_name, num_classes=1000, pretrained=True, freeze_backbone=False):
    """
    Get pre-trained model with custom classifier.
    
    Parameters
    ----------
    model_name : str
        Model architecture: 'resnet18', 'resnet50', 'efficientnet_b0', 
        'vit_base', 'mobilenet_v3'
    num_classes : int
        Number of output classes
    pretrained : bool
        Load pre-trained weights
    freeze_backbone : bool
        Freeze backbone layers
    
    Returns
    -------
    model : nn.Module
        Model ready for transfer learning
    """
    model_name = model_name.lower()
    
    # ResNet models
    if model_name == 'resnet18':
        model = models.resnet18(pretrained=pretrained)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
        
    elif model_name == 'resnet34':
        model = models.resnet34(pretrained=pretrained)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
        
    elif model_name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
        
    elif model_name == 'resnet101':
        model = models.resnet101(pretrained=pretrained)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
        
    # EfficientNet models (using torchvision or timm)
    elif model_name.startswith('efficientnet'):
        if TIMM_AVAILABLE:
            model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
        else:
            # Fallback to torchvision
            if model_name == 'efficientnet_b0':
                model = models.efficientnet_b0(pretrained=pretrained)
            elif model_name == 'efficientnet_b1':
                model = models.efficientnet_b1(pretrained=pretrained)
            elif model_name == 'efficientnet_b2':
                model = models.efficientnet_b2(pretrained=pretrained)
            elif model_name == 'efficientnet_b3':
                model = models.efficientnet_b3(pretrained=pretrained)
            else:
                raise ValueError(f"EfficientNet variant {model_name} not available without timm")
            
            num_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_features, num_classes)
    
    # Vision Transformer
    elif model_name.startswith('vit'):
        if not TIMM_AVAILABLE:
            raise ValueError("Vision Transformer requires timm library: pip install timm")
        
        model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    
    # MobileNet
    elif model_name.startswith('mobilenet'):
        if model_name == 'mobilenet_v2':
            model = models.mobilenet_v2(pretrained=pretrained)
            num_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_features, num_classes)
        elif model_name == 'mobilenet_v3_small':
            model = models.mobilenet_v3_small(pretrained=pretrained)
            num_features = model.classifier[3].in_features
            model.classifier[3] = nn.Linear(num_features, num_classes)
        elif model_name == 'mobilenet_v3_large':
            model = models.mobilenet_v3_large(pretrained=pretrained)
            num_features = model.classifier[3].in_features
            model.classifier[3] = nn.Linear(num_features, num_classes)
        else:
            raise ValueError(f"Unknown MobileNet variant: {model_name}")
    
    # VGG
    elif model_name.startswith('vgg'):
        if model_name == 'vgg16':
            model = models.vgg16(pretrained=pretrained)
        elif model_name == 'vgg19':
            model = models.vgg19(pretrained=pretrained)
        else:
            raise ValueError(f"Unknown VGG variant: {model_name}")
        
        num_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_features, num_classes)
    
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Freeze backbone if requested
    if freeze_backbone:
        freeze_backbone_layers(model)
    
    return model


def freeze_backbone_layers(model):
    """Freeze all layers except the final classifier."""
    for param in model.parameters():
        param.requires_grad = False
    
    # Unfreeze classifier
    if hasattr(model, 'fc'):  # ResNet
        for param in model.fc.parameters():
            param.requires_grad = True
    elif hasattr(model, 'classifier'):  # EfficientNet, VGG, MobileNet
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif hasattr(model, 'head'):  # ViT
        for param in model.head.parameters():
            param.requires_grad = True


def get_model_info(model):
    """
    Get model information.
    
    Returns
    -------
    info : dict
        Model parameters, trainable parameters, and size
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Calculate model size in MB
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    size_mb = (param_size + buffer_size) / 1024 / 1024
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'frozen_params': total_params - trainable_params,
        'size_mb': size_mb
    }


class CustomClassifier(nn.Module):
    """
    Custom classifier head with dropout and batch normalization.
    
    Parameters
    ----------
    input_features : int
        Number of input features
    num_classes : int
        Number of output classes
    hidden_sizes : list, optional
        Hidden layer sizes
    dropout : float
        Dropout rate
    """
    
    def __init__(self, input_features, num_classes, hidden_sizes=None, dropout=0.5):
        super(CustomClassifier, self).__init__()
        
        layers = []
        
        if hidden_sizes is not None:
            # Multi-layer classifier
            prev_size = input_features
            for hidden_size in hidden_sizes:
                layers.extend([
                    nn.Linear(prev_size, hidden_size),
                    nn.BatchNorm1d(hidden_size),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout)
                ])
                prev_size = hidden_size
            
            layers.append(nn.Linear(prev_size, num_classes))
        else:
            # Simple classifier
            layers.extend([
                nn.Dropout(dropout),
                nn.Linear(input_features, num_classes)
            ])
        
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.classifier(x)


def replace_classifier(model, num_classes, hidden_sizes=None, dropout=0.5):
    """
    Replace model's classifier with custom one.
    
    Parameters
    ----------
    model : nn.Module
        Pre-trained model
    num_classes : int
        Number of output classes
    hidden_sizes : list, optional
        Hidden layer sizes for custom classifier
    dropout : float
        Dropout rate
    
    Returns
    -------
    model : nn.Module
        Model with replaced classifier
    """
    # Identify classifier and input features
    if hasattr(model, 'fc'):  # ResNet
        input_features = model.fc.in_features
        model.fc = CustomClassifier(input_features, num_classes, hidden_sizes, dropout)
    elif hasattr(model, 'classifier'):  # EfficientNet, VGG, MobileNet
        if isinstance(model.classifier, nn.Sequential):
            input_features = model.classifier[-1].in_features
            model.classifier = CustomClassifier(input_features, num_classes, hidden_sizes, dropout)
        else:
            input_features = model.classifier.in_features
            model.classifier = CustomClassifier(input_features, num_classes, hidden_sizes, dropout)
    elif hasattr(model, 'head'):  # ViT
        input_features = model.head.in_features
        model.head = CustomClassifier(input_features, num_classes, hidden_sizes, dropout)
    else:
        raise ValueError("Cannot identify classifier layer")
    
    return model
