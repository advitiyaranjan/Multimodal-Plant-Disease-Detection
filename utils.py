"""
Utility Functions for PlantGPT
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from loguru import logger
import random


def set_seed(seed: int):
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Random seed set to {seed}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count trainable and total parameters in model
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total_params - trainable_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': non_trainable
    }


def get_model_size_mb(model: nn.Module) -> float:
    """
    Get model size in MB
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in MB
    """
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
    return size_mb


def create_optimizer(
    model_params,
    optimizer_name: str = 'adamw',
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-5,
    **kwargs
) -> torch.optim.Optimizer:
    """
    Create optimizer
    
    Args:
        model_params: Model parameters
        optimizer_name: Name of optimizer (adamw, adam, sgd)
        learning_rate: Learning rate
        weight_decay: Weight decay
        **kwargs: Additional optimizer arguments
        
    Returns:
        Optimizer instance
    """
    if optimizer_name.lower() == 'adamw':
        return torch.optim.AdamW(
            model_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            **kwargs
        )
    elif optimizer_name.lower() == 'adam':
        return torch.optim.Adam(
            model_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            **kwargs
        )
    elif optimizer_name.lower() == 'sgd':
        return torch.optim.SGD(
            model_params,
            lr=learning_rate,
            momentum=kwargs.get('momentum', 0.9),
            weight_decay=weight_decay,
            **{k: v for k, v in kwargs.items() if k != 'momentum'}
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str = 'cosine',
    total_steps: Optional[int] = None,
    **kwargs
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Create learning rate scheduler
    
    Args:
        optimizer: Optimizer instance
        scheduler_name: Name of scheduler
        total_steps: Total training steps
        **kwargs: Additional scheduler arguments
        
    Returns:
        Scheduler instance
    """
    if scheduler_name.lower() == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=kwargs.get('T_max', 100),
            eta_min=kwargs.get('eta_min', 1e-6)
        )
    elif scheduler_name.lower() == 'linear':
        return torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=kwargs.get('start_factor', 1.0),
            end_factor=kwargs.get('end_factor', 0.0),
            total_iters=total_steps or 100
        )
    elif scheduler_name.lower() == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=kwargs.get('step_size', 30),
            gamma=kwargs.get('gamma', 0.1)
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")


def save_checkpoint(
    model_dict: Dict,
    epoch: int,
    save_path: str,
    is_best: bool = False
):
    """
    Save training checkpoint
    
    Args:
        model_dict: Dictionary with model states
        epoch: Current epoch
        save_path: Path to save checkpoint
        is_best: Whether this is the best model
    """
    checkpoint = {
        'epoch': epoch,
        **model_dict
    }
    
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(checkpoint, save_path)
    logger.info(f"Checkpoint saved: {save_path}")
    
    if is_best:
        best_path = save_path.parent / 'best_model.pth'
        torch.save(checkpoint, best_path)
        logger.info(f"Best model saved: {best_path}")


def load_checkpoint(
    checkpoint_path: str,
    models: Dict[str, nn.Module],
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    device: str = 'cpu'
) -> int:
    """
    Load training checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint
        models: Dictionary of models
        optimizer: Optimizer instance
        scheduler: Scheduler instance
        device: Device to load on
        
    Returns:
        Starting epoch
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    for model_name, model in models.items():
        if model_name in checkpoint:
            model.load_state_dict(checkpoint[model_name])
            logger.info(f"Loaded {model_name} from checkpoint")
    
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        logger.info("Loaded optimizer state")
    
    if scheduler is not None and 'scheduler' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler'])
        logger.info("Loaded scheduler state")
    
    start_epoch = checkpoint.get('epoch', 0)
    logger.info(f"Resuming from epoch {start_epoch}")
    
    return start_epoch


def freeze_model(model: nn.Module):
    """
    Freeze all parameters in model
    
    Args:
        model: PyTorch model
    """
    for param in model.parameters():
        param.requires_grad = False
    logger.info(f"Froze {model.__class__.__name__}")


def unfreeze_model(model: nn.Module):
    """
    Unfreeze all parameters in model
    
    Args:
        model: PyTorch model
    """
    for param in model.parameters():
        param.requires_grad = True
    logger.info(f"Unfroze {model.__class__.__name__}")


def freeze_bn_layers(model: nn.Module):
    """
    Freeze batch normalization layers
    
    Args:
        model: PyTorch model
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d):
            module.eval()
    logger.info("Froze batch norm layers")


def get_device() -> torch.device:
    """
    Get available device (GPU or CPU)
    
    Returns:
        Device instance
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device('cpu')
        logger.info("Using CPU")
    
    return device


def mixed_precision_enabled() -> bool:
    """Check if mixed precision is available"""
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


class AverageMeter:
    """Tracks metric averages"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        return f"{self.avg:.4f}"


def compute_metrics(
    predictions: np.ndarray,
    targets: np.ndarray
) -> Dict[str, float]:
    """
    Compute evaluation metrics
    
    Args:
        predictions: Predicted class indices
        targets: Ground truth class indices
        
    Returns:
        Dictionary with metrics
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    metrics = {
        'accuracy': accuracy_score(targets, predictions),
        'precision': precision_score(targets, predictions, average='macro', zero_division=0),
        'recall': recall_score(targets, predictions, average='macro', zero_division=0),
        'f1': f1_score(targets, predictions, average='macro', zero_division=0)
    }
    
    return metrics


def print_model_summary(
    model: nn.Module,
    input_shape: Tuple,
    device: str = 'cpu'
):
    """
    Print model architecture summary
    
    Args:
        model: PyTorch model
        input_shape: Input tensor shape
        device: Device
    """
    try:
        from torchsummary import summary
        summary(model, input_shape)
    except ImportError:
        logger.warning("torchsummary not installed. Using parameter count instead.")
        params = count_parameters(model)
        logger.info(f"Total parameters: {params['total']:,}")
        logger.info(f"Trainable parameters: {params['trainable']:,}")
        logger.info(f"Model size: {get_model_size_mb(model):.2f} MB")
