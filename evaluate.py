"""
Evaluation Module for PlantGPT
Generates comprehensive evaluation metrics, visualizations, and reports
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score
)
import json
import pandas as pd
from loguru import logger


class ModelEvaluator:
    """
    Comprehensive model evaluator for PlantGPT
    """
    
    def __init__(
        self,
        output_dir: str = 'outputs/evaluation',
        num_classes: int = 38,
        class_names: List[str] = None
    ):
        """
        Initialize evaluator
        
        Args:
            output_dir: Directory for saving evaluation outputs
            num_classes: Number of disease classes
            class_names: List of class names
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        
        # Evaluation storage
        self.predictions = []
        self.targets = []
        self.confidences = []
        self.misclassified_samples = []
    
    def evaluate_batch(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        images: torch.Tensor = None,
        image_paths: List[str] = None
    ) -> Dict[str, float]:
        """
        Evaluate a batch of predictions
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            labels: Ground truth labels [batch_size]
            images: Input images for visualization
            image_paths: Paths to input images
            
        Returns:
            Batch metrics
        """
        # Get predictions
        preds = logits.argmax(dim=1)
        confs = torch.softmax(logits, dim=1).max(dim=1)[0]
        
        # Store for later analysis
        self.predictions.extend(preds.cpu().numpy())
        self.targets.extend(labels.cpu().numpy())
        self.confidences.extend(confs.cpu().numpy())
        
        # Find misclassified samples
        misclassified = preds != labels
        if misclassified.any() and images is not None:
            for idx in torch.where(misclassified)[0]:
                self.misclassified_samples.append({
                    'image': images[idx].cpu(),
                    'predicted': preds[idx].item(),
                    'target': labels[idx].item(),
                    'confidence': confs[idx].item(),
                    'path': image_paths[idx] if image_paths else None
                })
        
        # Batch metrics
        batch_acc = (preds == labels).float().mean().item()
        
        return {'batch_accuracy': batch_acc}
    
    def generate_report(self) -> Dict:
        """
        Generate comprehensive evaluation report
        
        Returns:
            Dictionary with all metrics
        """
        logger.info("Generating evaluation report...")
        
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        confidences = np.array(self.confidences)
        
        # Overall metrics
        accuracy = accuracy_score(targets, predictions)
        precision_macro = precision_score(targets, predictions, average='macro', zero_division=0)
        recall_macro = recall_score(targets, predictions, average='macro', zero_division=0)
        f1_macro = f1_score(targets, predictions, average='macro', zero_division=0)
        
        precision_weighted = precision_score(targets, predictions, average='weighted', zero_division=0)
        recall_weighted = recall_score(targets, predictions, average='weighted', zero_division=0)
        f1_weighted = f1_score(targets, predictions, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(
            targets, predictions, average=None, zero_division=0
        )
        recall_per_class = recall_score(
            targets, predictions, average=None, zero_division=0
        )
        f1_per_class = f1_score(
            targets, predictions, average=None, zero_division=0
        )
        
        report_dict = classification_report(
            targets, predictions,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        
        # Confidence statistics
        correct_mask = predictions == targets
        correct_confidences = confidences[correct_mask]
        incorrect_confidences = confidences[~correct_mask]
        
        metrics = {
            'overall': {
                'accuracy': float(accuracy),
                'precision_macro': float(precision_macro),
                'recall_macro': float(recall_macro),
                'f1_macro': float(f1_macro),
                'precision_weighted': float(precision_weighted),
                'recall_weighted': float(recall_weighted),
                'f1_weighted': float(f1_weighted),
                'num_samples': len(targets),
                'num_correct': int(correct_mask.sum()),
                'num_incorrect': int((~correct_mask).sum())
            },
            'confidence': {
                'mean_correct': float(correct_confidences.mean()) if len(correct_confidences) > 0 else 0.0,
                'mean_incorrect': float(incorrect_confidences.mean()) if len(incorrect_confidences) > 0 else 0.0,
                'std_correct': float(correct_confidences.std()) if len(correct_confidences) > 0 else 0.0,
                'std_incorrect': float(incorrect_confidences.std()) if len(incorrect_confidences) > 0 else 0.0
            },
            'per_class': {
                self.class_names[i]: {
                    'precision': float(precision_per_class[i]),
                    'recall': float(recall_per_class[i]),
                    'f1': float(f1_per_class[i]),
                    'support': int(report_dict[self.class_names[i]]['support'])
                }
                for i in range(len(self.class_names))
            },
            'classification_report': report_dict
        }
        
        # Save metrics
        metrics_file = self.output_dir / 'metrics.json'
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved: {metrics_file}")
        
        return metrics
    
    def plot_confusion_matrix(self):
        """Generate and save confusion matrix visualization"""
        logger.info("Generating confusion matrix...")
        
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        cm = confusion_matrix(targets, predictions, labels=range(self.num_classes))
        
        # Normalize for better visualization
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Plot
        plt.figure(figsize=(16, 14))
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Normalized Count'}
        )
        plt.title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Target', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save
        cm_file = self.output_dir / 'confusion_matrix.png'
        plt.savefig(cm_file, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved: {cm_file}")
        plt.close()
    
    def plot_roc_curves(self):
        """Generate and save ROC curves"""
        logger.info("Generating ROC curves...")
        
        predictions_array = np.array(self.predictions)
        targets_array = np.array(self.targets)
        
        # Convert to one-hot for ROC calculation
        targets_one_hot = np.eye(self.num_classes)[targets_array]
        
        # For multiclass ROC, use OvR (One-vs-Rest)
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        axes = axes.ravel()
        
        # Plot first 4 classes
        for i in range(min(4, self.num_classes)):
            fpr, tpr, _ = roc_curve(targets_one_hot[:, i], predictions_array == i)
            roc_auc = auc(fpr, tpr)
            
            axes[i].plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.3f}')
            axes[i].plot([0, 1], [0, 1], 'k--', lw=2)
            axes[i].set_xlabel('False Positive Rate')
            axes[i].set_ylabel('True Positive Rate')
            axes[i].set_title(f'ROC Curve: {self.class_names[i]}')
            axes[i].legend()
            axes[i].grid(alpha=0.3)
        
        plt.tight_layout()
        roc_file = self.output_dir / 'roc_curves.png'
        plt.savefig(roc_file, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curves saved: {roc_file}")
        plt.close()
    
    def plot_misclassified_samples(self, num_samples: int = 10):
        """Plot misclassified samples"""
        logger.info(f"Plotting top {num_samples} misclassified samples...")
        
        if len(self.misclassified_samples) == 0:
            logger.warning("No misclassified samples to visualize")
            return
        
        # Sort by confidence (highest first)
        sorted_samples = sorted(
            self.misclassified_samples,
            key=lambda x: x['confidence'],
            reverse=True
        )[:num_samples]
        
        num_cols = 5
        num_rows = (len(sorted_samples) + num_cols - 1) // num_cols
        
        fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 3*num_rows))
        axes = axes.ravel()
        
        for idx, sample in enumerate(sorted_samples):
            image = sample['image'].permute(1, 2, 0).numpy()
            # Denormalize
            image = (image - image.min()) / (image.max() - image.min() + 1e-8)
            image = np.clip(image, 0, 1)
            
            predicted_name = self.class_names[sample['predicted']]
            target_name = self.class_names[sample['target']]
            confidence = sample['confidence']
            
            axes[idx].imshow(image)
            axes[idx].set_title(
                f"Pred: {predicted_name}\nTrue: {target_name}\nConf: {confidence:.3f}",
                fontsize=9, color='red'
            )
            axes[idx].axis('off')
        
        # Hide unused subplots
        for idx in range(len(sorted_samples), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        misclass_file = self.output_dir / 'misclassified_samples.png'
        plt.savefig(misclass_file, dpi=300, bbox_inches='tight')
        logger.info(f"Misclassified samples saved: {misclass_file}")
        plt.close()
    
    def plot_confidence_distribution(self):
        """Plot confidence score distribution"""
        logger.info("Plotting confidence distribution...")
        
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        confidences = np.array(self.confidences)
        
        correct_mask = predictions == targets
        correct_confs = confidences[correct_mask]
        incorrect_confs = confidences[~correct_mask]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(correct_confs, bins=30, alpha=0.7, label='Correct', color='green')
        axes[0].hist(incorrect_confs, bins=30, alpha=0.7, label='Incorrect', color='red')
        axes[0].set_xlabel('Confidence Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Confidence Distribution')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Box plot
        data_to_plot = [correct_confs, incorrect_confs]
        axes[1].boxplot(data_to_plot, labels=['Correct', 'Incorrect'])
        axes[1].set_ylabel('Confidence Score')
        axes[1].set_title('Confidence Score Comparison')
        axes[1].grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        conf_file = self.output_dir / 'confidence_distribution.png'
        plt.savefig(conf_file, dpi=300, bbox_inches='tight')
        logger.info(f"Confidence distribution saved: {conf_file}")
        plt.close()
    
    def save_misclassified_details(self):
        """Save detailed information about misclassified samples"""
        logger.info("Saving misclassified sample details...")
        
        details = []
        for sample in self.misclassified_samples:
            details.append({
                'predicted_class': self.class_names[sample['predicted']],
                'target_class': self.class_names[sample['target']],
                'confidence': float(sample['confidence']),
                'image_path': str(sample['path']) if sample['path'] else None
            })
        
        # Sort by confidence
        details = sorted(details, key=lambda x: x['confidence'], reverse=True)
        
        # Save to CSV
        df = pd.DataFrame(details)
        csv_file = self.output_dir / 'misclassified_details.csv'
        df.to_csv(csv_file, index=False)
        logger.info(f"Misclassified details saved: {csv_file}")
    
    def evaluate_all(self, save_visualizations: bool = True) -> Dict:
        """
        Run complete evaluation pipeline
        
        Args:
            save_visualizations: Whether to save visualizations
            
        Returns:
            Complete evaluation metrics
        """
        logger.info("Running complete evaluation pipeline...")
        
        # Generate metrics
        metrics = self.generate_report()
        
        # Generate visualizations
        if save_visualizations:
            self.plot_confusion_matrix()
            self.plot_roc_curves()
            self.plot_confidence_distribution()
            self.plot_misclassified_samples(num_samples=10)
            self.save_misclassified_details()
        
        logger.info(f"Evaluation completed. Results saved to {self.output_dir}")
        
        return metrics
