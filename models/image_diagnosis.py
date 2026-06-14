"""
Image-only diagnosis head for PlantGPT.
"""

import torch
import torch.nn as nn
from typing import Tuple


class ImageDiagnosisHead(nn.Module):
    """
    Predict plant, disease, and severity directly from image embeddings.
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        num_plants: int = 10,
        num_diseases: int = 20,
        dropout_rate: float = 0.2
    ):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate)
        )

        self.plant_classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.BatchNorm1d(embedding_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim // 2, num_plants)
        )

        self.disease_classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.BatchNorm1d(embedding_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim // 2, num_diseases)
        )

        self.severity_regressor = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.BatchNorm1d(embedding_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, image_embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.shared(image_embeddings)
        plant_logits = self.plant_classifier(features)
        disease_logits = self.disease_classifier(features)
        severity = self.severity_regressor(features)
        return plant_logits, disease_logits, severity
