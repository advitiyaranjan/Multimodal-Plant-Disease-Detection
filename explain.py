"""
Explainability Module for PlantGPT
Provides Grad-CAM, attention visualization, and other interpretability methods
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, List, Optional
from loguru import logger


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping
    Produces visual explanations for model predictions
    """
    
    def __init__(self, model: torch.nn.Module, target_layer: str):
        """
        Initialize Grad-CAM
        
        Args:
            model: The model to explain
            target_layer: Name of the layer to hook into
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Find target layer
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                module.register_forward_hook(forward_hook)
                module.register_backward_hook(backward_hook)
                logger.info(f"Registered hooks on layer: {name}")
                break
    
    def generate_cam(
        self,
        input_image: torch.Tensor,
        target_class: int,
        eigen_smooth: bool = False
    ) -> np.ndarray:
        """
        Generate Class Activation Map
        
        Args:
            input_image: Input image tensor [1, C, H, W]
            target_class: Target class for which to generate CAM
            eigen_smooth: Whether to smooth CAM
            
        Returns:
            CAM array [H, W]
        """
        # Forward pass
        self.model.eval()
        output = self.model(input_image)
        
        # Backward pass
        self.model.zero_grad()
        if isinstance(output, tuple):
            logits = output[0]
        else:
            logits = output
        
        target_logit = logits[0, target_class]
        target_logit.backward()
        
        # Calculate CAM
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # [C]
        
        # Weighted combination of activations
        cam = (weights.unsqueeze(-1).unsqueeze(-1) * activations).sum(dim=0)
        
        # ReLU to keep only positive activations
        cam = F.relu(cam)
        
        # Normalize
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        
        cam = cam.cpu().numpy()
        
        # Resize to input image size
        cam = cv2.resize(cam, (input_image.shape[-1], input_image.shape[-2]))
        
        return cam
    
    def visualize_and_save(
        self,
        image: np.ndarray,
        cam: np.ndarray,
        output_path: str,
        pred_class_name: str = "",
        confidence: float = 0.0
    ):
        """
        Visualize and save Grad-CAM
        
        Args:
            image: Original image [H, W, 3] in range [0, 1]
            cam: Class activation map [H, W]
            output_path: Path to save visualization
            pred_class_name: Predicted class name for title
            confidence: Confidence score
        """
        # Ensure image is in [0, 1]
        image = np.clip(image, 0, 1)
        
        # Apply colormap to CAM
        cam_colored = cv2.applyColorMap(
            (cam * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )
        cam_colored = cv2.cvtColor(cam_colored, cv2.COLOR_BGR2RGB) / 255.0
        
        # Overlay CAM on image
        overlay = 0.6 * image + 0.4 * cam_colored
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # CAM heatmap
        axes[1].imshow(cam, cmap='jet')
        axes[1].set_title('Grad-CAM')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(overlay)
        axes[2].set_title(f'Overlay\n{pred_class_name}\nConf: {confidence:.3f}')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Grad-CAM visualization saved: {output_path}")
        plt.close()


class AttentionVisualizer:
    """
    Visualizes image attention weights.
    """
    
    def __init__(self, output_dir: str = 'outputs/attention_maps'):
        """
        Initialize attention visualizer
        
        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def visualize_cross_attention(
        self,
        attention_weights: torch.Tensor,
        image: np.ndarray,
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Visualize cross-attention weights
        
        Args:
            attention_weights: Attention matrix [H, W] or [seq_len]
            image: Original image [H, W, 3]
            output_path: Path to save visualization
            
        Returns:
            Attention heatmap overlaid on image
        """
        # Ensure weights are numpy
        if isinstance(attention_weights, torch.Tensor):
            attention_weights = attention_weights.cpu().numpy()
        
        # Normalize attention weights
        attn_min = attention_weights.min()
        attn_max = attention_weights.max()
        if attn_max > attn_min:
            attention_weights = (attention_weights - attn_min) / (attn_max - attn_min)
        
        # If 1D attention, create heatmap
        if attention_weights.ndim == 1:
            # Map to image size
            attn_map = np.tile(attention_weights, (image.shape[0] // len(attention_weights) + 1, 1))
            attn_map = attn_map[:image.shape[0], :image.shape[1]]
        else:
            attn_map = attention_weights
            if attn_map.shape != image.shape[:2]:
                attn_map = cv2.resize(attn_map, (image.shape[1], image.shape[0]))
        
        # Apply colormap
        attn_colored = cv2.applyColorMap(
            (attn_map * 255).astype(np.uint8),
            cv2.COLORMAP_COOL
        )
        attn_colored = cv2.cvtColor(attn_colored, cv2.COLOR_BGR2RGB) / 255.0
        
        # Overlay on image
        overlay = 0.6 * image + 0.4 * attn_colored
        
        # Visualize
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(attn_map, cmap='cool')
        axes[1].set_title('Attention Weights')
        axes[1].axis('off')
        
        axes[2].imshow(overlay)
        axes[2].set_title('Attention Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Attention visualization saved: {output_path}")
        
        plt.close()
        
        return overlay
    
class FeatureVisualization:
    """
    Visualizes learned features from different layers
    """
    
    @staticmethod
    def visualize_filters(
        weight_tensor: torch.Tensor,
        output_path: str,
        num_filters: int = 16
    ):
        """
        Visualize convolutional filters
        
        Args:
            weight_tensor: Weight tensor from conv layer
            output_path: Path to save visualization
            num_filters: Number of filters to visualize
        """
        if weight_tensor.ndim == 4:
            # Conv2d weights
            weights = weight_tensor[:num_filters].cpu().numpy()
            
            # Normalize each filter
            weights = np.array([
                (w - w.min()) / (w.max() - w.min() + 1e-8)
                for w in weights
            ])
            
            # Plot filters
            fig, axes = plt.subplots(4, 4, figsize=(10, 10))
            axes = axes.ravel()
            
            for idx, w in enumerate(weights[:16]):
                # Average over channels
                w_avg = w.mean(axis=0)
                axes[idx].imshow(w_avg, cmap='gray')
                axes[idx].set_title(f'Filter {idx}')
                axes[idx].axis('off')
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Filter visualization saved: {output_path}")
            plt.close()
    
    @staticmethod
    def visualize_feature_maps(
        feature_maps: torch.Tensor,
        output_path: str,
        num_maps: int = 16
    ):
        """
        Visualize feature maps from a layer
        
        Args:
            feature_maps: Feature maps tensor [1, C, H, W]
            output_path: Path to save visualization
            num_maps: Number of maps to visualize
        """
        features = feature_maps[0].cpu().detach().numpy()
        
        # Select num_maps features
        indices = np.linspace(0, features.shape[0]-1, num_maps, dtype=int)
        
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        axes = axes.ravel()
        
        for idx, feature_idx in enumerate(indices):
            feature_map = features[feature_idx]
            
            # Normalize
            fm_min = feature_map.min()
            fm_max = feature_map.max()
            if fm_max > fm_min:
                feature_map = (feature_map - fm_min) / (fm_max - fm_min)
            
            axes[idx].imshow(feature_map, cmap='hot')
            axes[idx].set_title(f'Feature {feature_idx}')
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Feature map visualization saved: {output_path}")
        plt.close()
