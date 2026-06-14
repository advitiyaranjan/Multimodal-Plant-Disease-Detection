"""
Custom Loss Functions for PlantGPT
Supports multi-task learning with disease classification, plant classification, and severity estimation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskLoss(nn.Module):
    """
    Multi-task loss combining classification and regression losses
    """
    
    def __init__(
        self,
        plant_weight: float = 1.0,
        disease_weight: float = 1.0,
        severity_weight: float = 0.5,
        use_focal_loss: bool = False,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0
    ):
        """
        Initialize Multi-Task Loss
        
        Args:
            plant_weight: Weight for plant classification loss
            disease_weight: Weight for disease classification loss
            severity_weight: Weight for severity regression loss
            use_focal_loss: Whether to use focal loss for classification
            focal_alpha: Alpha parameter for focal loss
            focal_gamma: Gamma parameter for focal loss
        """
        super().__init__()
        
        self.plant_weight = plant_weight
        self.disease_weight = disease_weight
        self.severity_weight = severity_weight
        self.use_focal_loss = use_focal_loss
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        
        # Classification loss
        if use_focal_loss:
            self.classification_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            self.classification_loss = nn.CrossEntropyLoss()
        
        # Regression loss for severity
        self.regression_loss = nn.MSELoss()
    
    def forward(
        self,
        plant_logits: torch.Tensor,
        disease_logits: torch.Tensor,
        severity_pred: torch.Tensor,
        plant_labels: torch.Tensor,
        disease_labels: torch.Tensor,
        severity_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            plant_logits: [batch_size, num_plants]
            disease_logits: [batch_size, num_diseases]
            severity_pred: [batch_size, 1]
            plant_labels: [batch_size]
            disease_labels: [batch_size]
            severity_labels: [batch_size] or [batch_size, 1]
        
        Returns:
            Total loss scalar
        """
        # Plant classification loss
        plant_loss = self.classification_loss(plant_logits, plant_labels)
        
        # Disease classification loss
        disease_loss = self.classification_loss(disease_logits, disease_labels)
        
        # Severity regression loss
        if severity_labels.dim() == 1:
            severity_labels = severity_labels.unsqueeze(1)
        
        severity_loss = self.regression_loss(severity_pred, severity_labels.float())
        
        # Total weighted loss
        total_loss = (
            self.plant_weight * plant_loss +
            self.disease_weight * disease_loss +
            self.severity_weight * severity_loss
        )
        
        return total_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    Reference: "Focal Loss for Dense Object Detection" (Lin et al., 2017)
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        """
        Initialize Focal Loss
        
        Args:
            alpha: Weighting factor in [0, 1]
            gamma: Exponent of the modulating factor
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            inputs: [batch_size, num_classes]
            targets: [batch_size]
        
        Returns:
            Focal loss scalar
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p = torch.exp(-ce_loss)
        
        focal_loss = self.alpha * (1 - p) ** self.gamma * ce_loss
        
        return focal_loss.mean()


class DiceLoss(nn.Module):
    """
    Dice Loss for multi-class segmentation or classification
    """
    
    def __init__(self, smooth: float = 1.0, reduction: str = 'mean'):
        """
        Initialize Dice Loss
        
        Args:
            smooth: Smoothing constant
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            inputs: [batch_size, num_classes] (logits)
            targets: [batch_size] (class indices)
        
        Returns:
            Dice loss scalar
        """
        # Convert to probabilities
        probs = F.softmax(inputs, dim=1)
        
        # One-hot encode targets
        targets_one_hot = F.one_hot(targets, num_classes=inputs.size(1)).float()
        
        # Calculate intersection and union
        intersection = (probs * targets_one_hot).sum(dim=0)
        union = probs.sum(dim=0) + targets_one_hot.sum(dim=0)
        
        # Dice coefficient
        dice = 2 * intersection / (union + self.smooth)
        dice_loss = 1 - dice.mean()
        
        return dice_loss


class ArcFaceLoss(nn.Module):
    """
    ArcFace Loss for feature learning with angular margins
    """
    
    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        margin: float = 0.5,
        scale: float = 64.0
    ):
        """
        Initialize ArcFace Loss
        
        Args:
            num_classes: Number of classes
            embedding_dim: Embedding dimension
            margin: Angular margin in radians
            scale: Feature scale parameter
        """
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.scale = scale
        
        # Weight matrix (class centers)
        self.weight = nn.Parameter(torch.Tensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
    
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            embeddings: [batch_size, embedding_dim]
            labels: [batch_size]
        
        Returns:
            ArcFace loss scalar
        """
        # Normalize embeddings and weights
        embeddings = F.normalize(embeddings, dim=1)
        weights = F.normalize(self.weight, dim=1)
        
        # Calculate cosine similarity
        cos_theta = F.linear(embeddings, weights)  # [batch_size, num_classes]
        
        # Clamp to avoid numerical issues
        cos_theta = torch.clamp(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
        
        # Calculate angle
        theta = torch.acos(cos_theta)
        
        # Apply margin to target class
        target_logit = cos_theta.clone()
        target_logit[range(len(embeddings)), labels] = torch.cos(
            theta[range(len(embeddings)), labels] + self.margin
        )
        
        # Apply scale
        logits = target_logit * self.scale
        
        # CrossEntropy loss
        loss = F.cross_entropy(logits, labels)
        
        return loss
