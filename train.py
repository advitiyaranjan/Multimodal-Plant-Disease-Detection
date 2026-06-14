"""
PlantGPT Training Script
Comprehensive training pipeline with mixed precision, early stopping, and multi-task learning
"""

import sys
import yaml
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from datetime import datetime
from typing import Dict
import numpy as np
from tqdm import tqdm
from loguru import logger
from torch.utils.tensorboard import SummaryWriter

# Import project modules
from dataset import create_data_loaders
from models.image_encoder import ImageEncoder
from models.image_diagnosis import ImageDiagnosisHead
from models.losses import MultiTaskLoss


class PlantGPTTrainer:
    """
    Trainer class for PlantGPT image-based disease diagnosis
    """
    
    def __init__(self, config_path: str = 'configs/config.yaml'):
        """
        Initialize trainer
        
        Args:
            config_path: Path to configuration YAML file
        """
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup logging
        self.setup_logging()
        logger.info("PlantGPT Trainer initialized")
        logger.info(f"Configuration: {config_path}")
        
        # Set random seed
        self.seed = self.config['training']['seed']
        self.set_seed(self.seed)
        
        # Setup device
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() and self.config['training']['device'] == 'cuda'
            else 'cpu'
        )
        logger.info(f"Device: {self.device}")
        
        # Create directories
        self.create_directories()
        
        # Setup data loaders
        self.setup_data_loaders()
        
        # Setup models
        self.setup_models()
        
        # Setup training
        self.setup_training()
    
    def setup_logging(self):
        """Setup logging configuration"""
        log_dir = Path('outputs/logs')
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = log_dir / f"plantgpt_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logger.remove()  # Remove default handler
        logger.add(
            sys.stderr,
            format="<level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
            level="INFO"
        )
        logger.add(
            log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            level="DEBUG"
        )
    
    def setup_data_loaders(self):
        """Setup data loaders"""
        logger.info("Setting up data loaders...")
        
        dataset_config = self.config['dataset']
        
        self.train_loader, self.val_loader, self.test_loader, self.dataset_info = \
            create_data_loaders(
                data_dir=dataset_config['data_dir'],
                batch_size=dataset_config['batch_size'],
                num_workers=dataset_config['num_workers'],
                image_size=dataset_config['image_size'],
                train_split=dataset_config['train_split'],
                val_split=dataset_config['val_split'],
                test_split=dataset_config.get('test_split', 0.1),
                seed=self.seed
            )
        
        self.num_classes = self.dataset_info['num_classes']
        self.num_plants = self.dataset_info.get('num_plants', len(self.config['plants']))
        logger.info(f"Dataset info: {self.dataset_info}")
    
    def setup_models(self):
        """Setup model components"""
        logger.info("Setting up models...")
        
        model_config = self.config['model']
        
        # Image encoder
        self.image_encoder = ImageEncoder(
            model_name=model_config['image_encoder']['name'],
            embedding_dim=model_config['image_encoder']['embedding_dim'],
            pretrained=model_config['image_encoder']['pretrained'],
            freeze_backbone=model_config['image_encoder']['freeze_backbone'],
            dropout_rate=model_config['image_encoder']['dropout_rate']
        ).to(self.device)
        
        # Image-only diagnosis head
        head_config = model_config.get('diagnosis_head', {})
        self.diagnosis_head = ImageDiagnosisHead(
            embedding_dim=model_config['image_encoder']['embedding_dim'],
            num_plants=self.num_plants,
            num_diseases=self.num_classes,
            dropout_rate=head_config.get('dropout_rate', 0.2)
        ).to(self.device)
        
        logger.info(f"Image Encoder: {model_config['image_encoder']['name']}")
        logger.info("Diagnosis mode: image-only")
        logger.info(f"Plant classes: {self.num_plants}, disease classes: {self.num_classes}")
    
    def setup_training(self):
        """Setup training components"""
        logger.info("Setting up training...")
        
        training_config = self.config['training']
        loss_config = self.config['model']['loss_config']
        
        # Loss function
        self.criterion = MultiTaskLoss(
            plant_weight=loss_config['plant_weight'],
            disease_weight=loss_config['disease_weight'],
            severity_weight=loss_config['severity_weight'],
            use_focal_loss=loss_config['use_focal_loss'],
            focal_alpha=loss_config['focal_alpha'],
            focal_gamma=loss_config['focal_gamma']
        )
        
        # Optimizer - collect parameters from all models
        params = list(self.image_encoder.parameters()) + \
                 list(self.diagnosis_head.parameters())
        
        # Convert learning rate to float
        lr = float(training_config['learning_rate']) if isinstance(training_config['learning_rate'], str) else training_config['learning_rate']
        wd = float(training_config['weight_decay']) if isinstance(training_config['weight_decay'], str) else training_config['weight_decay']
        
        if training_config['optimizer'] == 'adamw':
            self.optimizer = optim.AdamW(
                params,
                lr=lr,
                weight_decay=wd
            )
        elif training_config['optimizer'] == 'adam':
            self.optimizer = optim.Adam(
                params,
                lr=training_config['learning_rate'],
                weight_decay=training_config['weight_decay']
            )
        else:
            self.optimizer = optim.SGD(
                params,
                lr=training_config['learning_rate'],
                momentum=0.9,
                weight_decay=training_config['weight_decay']
            )
        
        # Scheduler
        if training_config['scheduler'] == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=training_config['cosine_T_max']
            )
        else:
            self.scheduler = optim.lr_scheduler.LinearLR(self.optimizer)
        
        # Mixed precision
        self.use_amp = training_config['use_amp'] and self.device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None
        
        # TensorBoard
        self.writer = SummaryWriter(training_config['tensorboard_dir'])
        
        # Training state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.global_step = 0
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary with training metrics
        """
        self.image_encoder.train()
        self.diagnosis_head.train()
        
        total_loss = 0.0
        total_samples = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [Train]")
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            disease_labels = batch['label'].to(self.device)
            plant_labels = batch['plant_label'].to(self.device)
            severity_labels = batch['severity_label'].to(self.device)
            
            # Forward pass
            if self.use_amp:
                with autocast():
                    image_embeddings = self.image_encoder(images)
                    plant_logits, disease_logits, severity = self.diagnosis_head(image_embeddings)
                    
                    loss = self.criterion(
                        plant_logits,
                        disease_logits,
                        severity,
                        plant_labels,
                        disease_labels,
                        severity_labels
                    )
                
                # Backward pass
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(self.image_encoder.parameters()) +
                    list(self.diagnosis_head.parameters()),
                    self.config['training']['max_grad_norm']
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                image_embeddings = self.image_encoder(images)
                plant_logits, disease_logits, severity = self.diagnosis_head(image_embeddings)
                
                loss = self.criterion(
                    plant_logits,
                    disease_logits,
                    severity,
                    plant_labels,
                    disease_labels,
                    severity_labels
                )
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.image_encoder.parameters()) +
                    list(self.diagnosis_head.parameters()),
                    self.config['training']['max_grad_norm']
                )
                self.optimizer.step()
            
            # Update metrics
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            
            pbar.set_postfix({'loss': total_loss / total_samples})
            
            # Log to tensorboard
            if batch_idx % self.config['training']['log_interval'] == 0:
                self.writer.add_scalar(
                    'train/loss',
                    loss.item(),
                    self.global_step
                )
                self.global_step += 1
        
        avg_loss = total_loss / total_samples
        return {'train_loss': avg_loss}
    
    @torch.no_grad()
    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Validate for one epoch
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary with validation metrics
        """
        self.image_encoder.eval()
        self.diagnosis_head.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1} [Val]")
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            disease_labels = batch['label'].to(self.device)
            plant_labels = batch['plant_label'].to(self.device)
            severity_labels = batch['severity_label'].to(self.device)
            
            if self.use_amp:
                with autocast():
                    image_embeddings = self.image_encoder(images)
                    plant_logits, disease_logits, severity = self.diagnosis_head(image_embeddings)
                    
                    loss = self.criterion(
                        plant_logits,
                        disease_logits,
                        severity,
                        plant_labels,
                        disease_labels,
                        severity_labels
                    )
            else:
                image_embeddings = self.image_encoder(images)
                plant_logits, disease_logits, severity = self.diagnosis_head(image_embeddings)
                
                loss = self.criterion(
                    plant_logits,
                    disease_logits,
                    severity,
                    plant_labels,
                    disease_labels,
                    severity_labels
                )
            
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            
            # Calculate accuracy
            preds = disease_logits.argmax(dim=1)
            total_correct += (preds == disease_labels).sum().item()
            total_samples += batch_size
            
            pbar.set_postfix({
                'loss': total_loss / total_samples,
                'acc': total_correct / total_samples
            })
        
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        
        self.writer.add_scalar('val/loss', avg_loss, epoch)
        self.writer.add_scalar('val/accuracy', avg_acc, epoch)
        
        return {'val_loss': avg_loss, 'val_accuracy': avg_acc}
    
    def train(self):
        """Main training loop"""
        epochs = self.config['training']['epochs']
        patience = self.config['training']['early_stopping_patience']
        
        logger.info("Starting training...")
        
        for epoch in range(epochs):
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate_epoch(epoch)
            
            # Log metrics
            logger.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {train_metrics['train_loss']:.4f}, "
                f"Val Loss: {val_metrics['val_loss']:.4f}, "
                f"Val Acc: {val_metrics['val_accuracy']:.4f}"
            )
            
            # Scheduler step
            self.scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % self.config['training']['save_checkpoint_interval'] == 0:
                self.save_checkpoint(epoch)
            
            # Early stopping
            if val_metrics['val_loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['val_loss']
                self.patience_counter = 0
                
                if self.config['training']['save_best_model']:
                    self.save_checkpoint(epoch, is_best=True)
            else:
                self.patience_counter += 1
                if self.patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        logger.info("Training completed!")
        self.writer.close()
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save checkpoint"""
        checkpoint_dir = Path(self.config['training']['checkpoint_dir'])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'image_encoder': self.image_encoder.state_dict(),
            'diagnosis_head': self.diagnosis_head.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        if is_best:
            path = checkpoint_dir / 'best_model.pth'
        else:
            path = checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pth'
        
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved: {path}")
    
    def create_directories(self):
        """Create necessary directories"""
        dirs = [
            'dataset',
            'outputs',
            'outputs/logs',
            'outputs/evaluation',
            'outputs/tensorboard',
            'checkpoints',
            'recommendation'
        ]
        
        for dir_path in dirs:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    @staticmethod
    def set_seed(seed: int):
        """Set random seed for reproducibility"""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='PlantGPT Training Script')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Path to configuration file'
    )
    
    args = parser.parse_args()
    
    # Create trainer and start training
    trainer = PlantGPTTrainer(config_path=args.config)
    trainer.train()


if __name__ == '__main__':
    main()
