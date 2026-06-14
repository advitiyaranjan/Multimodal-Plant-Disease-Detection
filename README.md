# PlantGPT: Image-Based AI for Plant Disease Detection

A research-grade PyTorch project for image-based plant disease detection and recommendation. PlantGPT diagnoses diseases from plant images across multiple species and provides actionable treatment recommendations.

## 🎯 Features

### Core Capabilities
- **Image-Based Diagnosis**: Detects plant diseases directly from leaf images
- **Multi-Crop Support**: Detects diseases across 10+ plant species (expanded from single-crop alternatives)
- **Severity Estimation**: Predicts disease severity level (0-1 scale)
- **Explainability**: Grad-CAM and attention visualization for model interpretability
- **Recommendation Engine**: Provides symptoms, prevention, and treatment recommendations
- **Production Ready**: FastAPI deployment with REST API endpoints

### Technical Highlights
- Mixed Precision Training (AMP) with gradient accumulation
- Early stopping and checkpoint management
- Multi-GPU support for distributed training
- Focal Loss for handling class imbalance
- TensorBoard and Weights & Biases integration
- Comprehensive evaluation metrics and visualizations

## 📋 Requirements

### System Requirements
- Python 3.11+
- CUDA 11.8+ (for GPU acceleration)
- 8GB+ VRAM for inference, 16GB+ for training
- 50GB+ disk space for dataset and checkpoints

### Key Dependencies
- PyTorch 2.1.0+
- timm 0.9.12+ (PyTorch Image Models)
- FastAPI for deployment
- TensorBoard for monitoring

See `requirements.txt` for complete dependency list.

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or create project
cd PlantGPT

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Preparation

```bash
# Expected directory structure:
dataset/
├── train/
│   ├── Apple___Apple_scab/
│   ├── Tomato___Early_blight/
│   └── ...
├── val/
└── test/
```

### 3. Train Model

```bash
# Basic training
python train.py --config configs/config.yaml

# Monitor with TensorBoard
tensorboard --logdir outputs/tensorboard/
```

### 4. Evaluate Model

```bash
# Generate evaluation metrics and visualizations
python -c "
from evaluate import ModelEvaluator
evaluator = ModelEvaluator()
# Load predictions and targets
metrics = evaluator.evaluate_all(save_visualizations=True)
"
```

### 5. Deploy API

```bash
# Start FastAPI server
python app.py

# API will be available at http://localhost:8000
# Interactive docs: http://localhost:8000/docs
```

## 📊 Project Structure

```
PlantGPT/
├── configs/
│   └── config.yaml              # Main configuration file
├── models/
│   ├── image_encoder.py         # Vision Mamba encoder
│   ├── image_diagnosis.py       # Image-only prediction head
│   └── losses.py                # Custom loss functions
├── recommendation/
│   └── recommender.py           # Disease recommendation engine
├── dataset.py                   # Data loading and augmentation
├── train.py                     # Training pipeline
├── evaluate.py                  # Evaluation and metrics
├── explain.py                   # Explainability (Grad-CAM, attention)
├── app.py                       # FastAPI deployment
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── notebooks/                   # Jupyter notebooks for exploration
```

## 🔧 Configuration

Edit `configs/config.yaml` to customize:

```yaml
model:
  image_encoder:
    name: "vision_mamba_small"
    embedding_dim: 768
    pretrained: true

  diagnosis_head:
    dropout_rate: 0.2

training:
  epochs: 100
  learning_rate: 1e-4
  batch_size: 32
  use_amp: true  # Mixed precision
  device: "cuda"
```

## 🎓 Model Architecture

### Image Branch
- Backbone: Vision Mamba-style `mambaout_small` from timm
- Output: 768-dim image embeddings
- Augmentations: Random crops, flips, color jitter, rotation

### Diagnosis Head
- Uses image embeddings only
- Predicts plant class, disease class, and severity

### Outputs
1. **Plant Classification**: 10 classes (Apple, Tomato, Potato, etc.)
2. **Disease Classification**: 38 classes (disease-specific)
3. **Severity Regression**: 0-1 scale

## 📈 Training Pipeline

### Features
- **Data Augmentation**: Albumentations library for efficient augmentation
- **Mixed Precision**: Automatic Mixed Precision (AMP) for 2x speedup
- **Gradient Clipping**: Prevents training instability
- **Early Stopping**: Stops training when validation loss plateaus
- **Checkpoint Management**: Saves best model and periodic checkpoints
- **Learning Rate Scheduling**: Cosine annealing with warm-up

### Loss Functions
- **MultiTaskLoss**: Weighted combination of plant/disease/severity losses
- **FocalLoss**: Handles class imbalance

## 📊 Evaluation Metrics

The evaluation module generates:

1. **Classification Metrics**
   - Accuracy, Precision, Recall, F1-Score
   - Macro and Weighted averages
   - Per-class metrics

2. **Visualizations**
   - Confusion matrix (normalized)
   - ROC curves for each class
   - Confidence distribution histograms
   - Misclassified sample analysis

3. **Reports**
   - Classification report (scikit-learn format)
   - JSON metrics export
   - CSV with misclassified samples

## 🔍 Explainability

### Grad-CAM
Visualizes which regions of the image are important for predictions.

```python
from explain import GradCAM

gradcam = GradCAM(model=image_encoder, target_layer="backbone.conv_head")
cam = gradcam.generate_cam(image, target_class=0)
gradcam.visualize_and_save(image, cam, "output.png", pred_class_name="Early Blight", confidence=0.95)
```

### Attention Visualization
Shows image attention overlays when attention weights are available.

```python
from explain import AttentionVisualizer

visualizer = AttentionVisualizer()
visualizer.visualize_cross_attention(attention_weights, image, "attention.png")
```

## 💊 Recommendation Engine

Provides comprehensive disease management recommendations:

```python
from recommendation.recommender import Recommender

recommender = Recommender()
rec = recommender.get_recommendation(
    plant="Tomato",
    disease="Early_blight",
    confidence=0.95
)

print(recommender.format_recommendation_text(rec))
```

**Output includes:**
- Symptoms
- Prevention measures
- Chemical treatments
- Organic alternatives
- Urgency level

## 🌐 API Endpoints

### Health Check
```bash
GET /health
```

### Single Prediction
```bash
POST /predict
Content-Type: multipart/form-data

{
    "plant": "Tomato",
    "disease": "Early_blight",
    "confidence": 0.95,
    "severity": "Medium",
    "urgent_action": "Monitor closely and treat if necessary"
}
```

### Batch Prediction
```bash
POST /batch-predict
Content-Type: multipart/form-data
```

### Get Diseases
```bash
GET /diseases

{
    "diseases": [...],
    "total": 38
}
```

## 📚 Supported Diseases

### Crops Covered
- Apple (3 diseases + healthy)
- Blueberry (1 healthy)
- Cherry (2 diseases)
- Corn (4 diseases)
- Grape (5 diseases)
- Orange (1 disease)
- Peach (2 diseases)
- Pepper (2 diseases)
- Potato (3 diseases)
- Millets (3 diseases)
- Tomato (10 diseases)

**Total: 38 disease classes + healthy states**

## 🔬 Research Features

### Ablation Study
Compare performance across image backbones and diagnosis-head settings.

### Multi-Scale Learning
Capture features at different resolutions using `MultiScaleImageEncoder`.

## 📝 Citation

If you use PlantGPT in your research, please cite:

```bibtex
@software{plantgpt2024,
  title={PlantGPT: Image-Based AI for Plant Disease Detection},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/PlantGPT}
}
```

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 📧 Support

For issues, questions, or suggestions:
- Create an issue on GitHub
- Contact: your-email@example.com

## 🙏 Acknowledgments

- Dataset: PlantVillage dataset
- Vision Models: timm (PyTorch Image Models)

## 📖 Further Reading

- [Original PlantVillage Paper](https://arxiv.org/abs/1604.04004)
- [MambaOut](https://arxiv.org/abs/2405.07992)

## 🔄 Recent Updates

- ✅ Image-only diagnosis pipeline
- ✅ Support for 10+ crop types
- ✅ Grad-CAM and attention visualization
- ✅ FastAPI deployment
- ✅ Comprehensive evaluation metrics
- ⏳ Web interface (coming soon)
- ⏳ Mobile app (coming soon)

---

**Status**: Production Ready | **Last Updated**: June 2024 | **Version**: 1.0.0
