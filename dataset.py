"""
Dataset Module for PlantGPT
Handles image data loading with augmentations
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional, List
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


class PlantDiseaseDataset(Dataset):
    """
    Dataset for image-based plant disease detection.
    """
    
    def __init__(
        self,
        data_dir: str,
        image_size: int = 384,
        split: str = 'train',
        augment: bool = True
    ):
        """
        Initialize Dataset
        
        Args:
            data_dir: Path to dataset directory with subdirectories for each class
            image_size: Size to resize images to
            split: 'train', 'val', or 'test'
            augment: Whether to apply augmentations (True for train, False for val/test)
        """
        super().__init__()
        
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.split = split
        self.augment = augment and split == 'train'
        
        # Build image-class mapping
        self.images = []
        self.labels = []
        self.plant_labels = []
        self.severity_labels = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        self.plant_to_idx = {}
        self.idx_to_plant = {}
        
        class_idx = 0
        for class_dir in sorted(self.data_dir.iterdir()):
            if class_dir.is_dir():
                class_name = class_dir.name
                self.class_to_idx[class_name] = class_idx
                self.idx_to_class[class_idx] = class_name
                plant_name = self._extract_plant_name(class_name)
                if plant_name not in self.plant_to_idx:
                    plant_idx = len(self.plant_to_idx)
                    self.plant_to_idx[plant_name] = plant_idx
                    self.idx_to_plant[plant_idx] = plant_name
                else:
                    plant_idx = self.plant_to_idx[plant_name]
                severity = self._extract_severity(class_name)
                
                # Get all image files
                image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
                for img_file in class_dir.iterdir():
                    if img_file.suffix in image_extensions:
                        self.images.append(str(img_file))
                        self.labels.append(class_idx)
                        self.plant_labels.append(plant_idx)
                        self.severity_labels.append(severity)
                
                class_idx += 1
        
        # Image augmentations
        if self.augment:
            self.transform = A.Compose([
                A.Resize(height=image_size, width=image_size),
                A.RandomCrop(height=int(image_size*0.9), width=int(image_size*0.9), p=0.5),
                A.PadIfNeeded(min_height=image_size, min_width=image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.Rotate(limit=30, p=0.5),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
                A.GaussNoise(p=0.2),
                A.GaussianBlur(p=0.2),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(height=image_size, width=image_size),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
    
    def __len__(self) -> int:
        return len(self.images)

    @staticmethod
    def _extract_plant_name(class_name: str) -> str:
        """Extract plant/crop name from a PlantVillage-style class folder."""
        if '___' in class_name:
            return class_name.split('___', 1)[0]
        return class_name.split('_', 1)[0]

    @staticmethod
    def _extract_severity(class_name: str) -> float:
        """Return a binary disease-presence severity when no scored labels exist."""
        disease_name = class_name.split('___', 1)[1] if '___' in class_name else class_name
        return 0.0 if 'healthy' in disease_name.lower() else 1.0
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get single sample
        
        Args:
            idx: Index
            
        Returns:
            Dictionary with image and labels
        """
        # Load image
        img_path = self.images[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        # Get class label
        label = self.labels[idx]
        plant_label = self.plant_labels[idx]
        severity_label = self.severity_labels[idx]
        class_name = self.idx_to_class[label]
        
        return {
            'image': image,
            'label': torch.tensor(label, dtype=torch.long),
            'plant_label': torch.tensor(plant_label, dtype=torch.long),
            'severity_label': torch.tensor(severity_label, dtype=torch.float32),
            'class_name': class_name,
            'image_path': img_path
        }
    
    def get_class_weights(self) -> torch.Tensor:
        """Get class weights for imbalanced datasets"""
        unique, counts = np.unique(self.labels, return_counts=True)
        weights = 1.0 / counts
        weights = weights / weights.sum() * len(unique)
        
        class_weights = np.ones(len(self.class_to_idx))
        for cls_idx, weight in zip(unique, weights):
            class_weights[cls_idx] = weight
        
        return torch.tensor(class_weights, dtype=torch.float32)
    
    def get_class_names(self) -> List[str]:
        """Get list of class names"""
        return [self.idx_to_class[i] for i in sorted(self.idx_to_class.keys())]

    def get_plant_names(self) -> List[str]:
        """Get list of plant names."""
        return [self.idx_to_plant[i] for i in sorted(self.idx_to_plant.keys())]
    
    def get_split_info(self) -> Dict:
        """Get dataset split information"""
        return {
            'total_samples': len(self),
            'num_classes': len(self.class_to_idx),
            'num_plants': len(self.plant_to_idx),
            'class_names': self.get_class_names(),
            'plant_names': self.get_plant_names(),
            'class_counts': {
                self.idx_to_class[i]: self.labels.count(i)
                for i in range(len(self.class_to_idx))
            }
        }


def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 384,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """
    Create train, validation, and test data loaders
    
    Args:
        data_dir: Path to dataset directory
        batch_size: Batch size
        num_workers: Number of workers for data loading
        image_size: Image size
        train_split: Proportion of data for training
        val_split: Proportion of data for validation
        test_split: Proportion of data for testing
        seed: Random seed used for reproducible in-memory splitting
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader, dataset_info)
    """
    
    data_path = Path(data_dir)
    split_dirs = {
        'train': data_path / 'train',
        'val': data_path / 'val',
        'test': data_path / 'test'
    }

    def build_dataset(path: Path, split: str, augment: bool) -> PlantDiseaseDataset:
        return PlantDiseaseDataset(
            data_dir=str(path),
            image_size=image_size,
            split=split,
            augment=augment
        )

    if split_dirs['train'].is_dir() and split_dirs['val'].is_dir() and split_dirs['test'].is_dir():
        train_dataset = build_dataset(split_dirs['train'], 'train', True)
        val_dataset = build_dataset(split_dirs['val'], 'val', False)
        test_dataset = build_dataset(split_dirs['test'], 'test', False)
        dataset_info_source = train_dataset
    else:
        if abs((train_split + val_split + test_split) - 1.0) > 1e-6:
            raise ValueError("train_split, val_split, and test_split must add up to 1.0")

        train_base = build_dataset(data_path, 'train', True)
        val_base = build_dataset(data_path, 'val', False)
        test_base = build_dataset(data_path, 'test', False)

        total_size = len(train_base)
        train_size = int(total_size * train_split)
        val_size = int(total_size * val_split)
        test_size = total_size - train_size - val_size

        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(total_size, generator=generator).tolist()
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        train_dataset = torch.utils.data.Subset(train_base, train_indices)
        val_dataset = torch.utils.data.Subset(val_base, val_indices)
        test_dataset = torch.utils.data.Subset(test_base, test_indices)
        dataset_info_source = train_base
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Dataset info
    dataset_info = dataset_info_source.get_split_info()
    dataset_info['split_sizes'] = {
        'train': len(train_dataset),
        'val': len(val_dataset),
        'test': len(test_dataset)
    }
    
    return train_loader, val_loader, test_loader, dataset_info
