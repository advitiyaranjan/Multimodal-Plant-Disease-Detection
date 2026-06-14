"""
Image Encoder Module for PlantGPT
Uses Vision Mamba-style backbones for leaf image feature extraction
"""

import torch
import torch.nn as nn
import timm
import warnings


VISION_MAMBA_ALIASES = {
    "vision_mamba_tiny": "mambaout_tiny",
    "vision_mamba_small": "mambaout_small",
    "vision_mamba_base": "mambaout_base",
}


class ImageEncoder(nn.Module):
    """
    Image encoder using a Vision Mamba-style backbone from timm.
    """
    
    def __init__(
        self,
        model_name: str = "vision_mamba_small",
        embedding_dim: int = 768,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout_rate: float = 0.1
    ):
        """
        Initialize Image Encoder
        
        Args:
            model_name: Vision Mamba alias or timm model name
            embedding_dim: Output embedding dimension
            pretrained: Whether to use pretrained weights
            freeze_backbone: Whether to freeze backbone weights
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        self.model_name = model_name
        self.backbone_name = VISION_MAMBA_ALIASES.get(model_name, model_name)
        self.embedding_dim = embedding_dim
        
        # Load pretrained backbone
        try:
            self.backbone = timm.create_model(
                self.backbone_name,
                pretrained=pretrained,
                num_classes=0,
                global_pool='avg'
            )
        except Exception as exc:
            if not pretrained:
                raise
            warnings.warn(
                f"Could not load pretrained weights for {self.backbone_name}: {exc}. "
                "Using random initialization instead.",
                RuntimeWarning
            )
            self.backbone = timm.create_model(
                self.backbone_name,
                pretrained=False,
                num_classes=0,
                global_pool='avg'
            )
        
        # Get the feature dimension from backbone
        backbone_feat_dim = self.backbone.num_features
        
        # Projection layer to match embedding dimension
        self.projection = nn.Sequential(
            nn.Linear(backbone_feat_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input images [batch_size, 3, height, width]
            
        Returns:
            Image embeddings [batch_size, embedding_dim]
        """
        # Extract and pool backbone features. MambaOut returns NHWC feature maps
        # from forward_features, so pooling here keeps the projection stable
        # across leaf image resolutions.
        features = self.backbone.forward_features(x)
        if features.ndim == 4:
            if features.shape[-1] == self.backbone.num_features:
                features = features.mean(dim=(1, 2))
            else:
                features = features.mean(dim=(-2, -1))
        else:
            features = self.backbone.forward_head(features, pre_logits=True)
        
        # Project to embedding dimension
        embeddings = self.projection(features)  # [batch_size, embedding_dim]
        
        # L2 normalize embeddings
        embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
        
        return embeddings
    
    def unfreeze_backbone(self):
        """Unfreeze backbone weights for fine-tuning"""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def freeze_backbone(self):
        """Freeze backbone weights"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def get_config(self) -> dict:
        """Return model configuration"""
        return {
            'model_name': self.model_name,
            'backbone_name': self.backbone_name,
            'embedding_dim': self.embedding_dim,
            'backbone_features': self.backbone.num_features
        }


class MultiScaleImageEncoder(nn.Module):
    """
    Multi-scale image encoder that captures features at different levels.
    Not every Vision Mamba-style timm model supports features_only.
    """
    
    def __init__(
        self,
        model_name: str = "vision_mamba_small",
        embedding_dim: int = 768,
        pretrained: bool = True,
        num_scales: int = 3
    ):
        """
        Initialize Multi-Scale Image Encoder
        
        Args:
            model_name: Name of pretrained model
            embedding_dim: Output embedding dimension
            pretrained: Whether to use pretrained weights
            num_scales: Number of scales to extract features from
        """
        super().__init__()
        
        self.model_name = model_name
        self.backbone_name = VISION_MAMBA_ALIASES.get(model_name, model_name)
        self.embedding_dim = embedding_dim
        self.num_scales = num_scales
        
        # Load model with return intermediate features
        self.backbone = timm.create_model(
            self.backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-3, -2, -1)  # Get last 3 feature maps
        )
        
        # Get feature dimensions for each scale
        self.feat_dims = self.backbone.feature_info.channels()
        
        # Projection layers for each scale
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(dim, embedding_dim),
                nn.BatchNorm1d(embedding_dim),
                nn.GELU()
            ) for dim in self.feat_dims
        ])
        
        # Final fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * num_scales, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with multi-scale features
        
        Args:
            x: Input images [batch_size, 3, height, width]
            
        Returns:
            Multi-scale embeddings [batch_size, embedding_dim]
        """
        # Extract multi-scale features
        features = self.backbone(x)
        
        # Project each scale
        projections = [
            proj(feat) for proj, feat in zip(self.projections, features)
        ]
        
        # Concatenate all scales
        multi_scale_features = torch.cat(projections, dim=1)
        
        # Fuse scales
        embeddings = self.fusion(multi_scale_features)
        
        # L2 normalize
        embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
        
        return embeddings
