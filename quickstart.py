#!/usr/bin/env python3
"""
Quick Start Script for PlantGPT
Demonstrates how to use the PlantGPT system step by step
"""

import os
import sys
from pathlib import Path
from loguru import logger

# Configure logging
logger.remove()
logger.add(sys.stderr, level="INFO")


def main():
    """Main quick start guide"""
    
    print("\n" + "="*70)
    print("PlantGPT Quick Start Guide")
    print("="*70 + "\n")
    
    # Step 1: Check environment
    print("Step 1: Environment Setup")
    print("-" * 70)
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"✓ CUDA Available: {torch.cuda.get_device_name(0)}")
            print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            print("⚠ CUDA not available - will use CPU (slower)")
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return
    
    # Step 2: Dataset preparation
    print("\nStep 2: Dataset Preparation")
    print("-" * 70)
    
    dataset_path = Path("dataset")
    if dataset_path.exists():
        print(f"✓ Dataset directory found: {dataset_path}")
        
        # Count images
        train_path = dataset_path / "train"
        if train_path.exists():
            image_count = len(list(train_path.rglob("*.jpg"))) + \
                         len(list(train_path.rglob("*.png")))
            print(f"✓ Found {image_count} training images")
    else:
        print(f"⚠ Dataset directory not found at {dataset_path}")
        print("  Create dataset structure:")
        print("  dataset/")
        print("  ├── train/")
        print("  │   ├── Plant___Disease/")
        print("  │   └── ...")
    
    # Step 3: Training
    print("\nStep 3: Training")
    print("-" * 70)
    print("Command: python train.py --config configs/config.yaml")
    print("Options:")
    print("  - Checkpoints saved to: checkpoints/")
    print("  - Logs saved to: outputs/logs/")
    print("  - TensorBoard: tensorboard --logdir outputs/tensorboard/")
    
    # Step 4: Evaluation
    print("\nStep 4: Evaluation")
    print("-" * 70)
    print("After training, evaluate with:")
    print("  python -c 'from evaluate import ModelEvaluator; ")
    print("  evaluator = ModelEvaluator(output_dir=\"outputs/evaluation\"); ")
    print("  metrics = evaluator.evaluate_all()'")
    print("Outputs: confusion matrix, ROC curves, metrics.json")
    
    # Step 5: Deployment
    print("\nStep 5: Deployment")
    print("-" * 70)
    print("Start API server:")
    print("  python app.py")
    print("API Documentation: http://localhost:8000/docs")
    print("Example prediction:")
    print("  curl -X POST http://localhost:8000/predict \\")
    print("    -F 'file=@plant_image.jpg'")
    
    # Step 6: Configuration
    print("\nStep 6: Configuration")
    print("-" * 70)
    print("Edit configs/config.yaml to customize:")
    print("  - Vision Mamba backbone settings")
    print("  - Training hyperparameters (learning rate, batch size, epochs)")
    print("  - Dataset paths")
    print("  - Evaluation settings")
    
    # Step 7: Explainability
    print("\nStep 7: Model Explainability")
    print("-" * 70)
    print("Generate explanations:")
    print("  from explain import GradCAM")
    print("  gradcam = GradCAM(model, target_layer='backbone.conv_head')")
    print("  cam = gradcam.generate_cam(image, target_class)")
    print("  gradcam.visualize_and_save(image, cam, 'output.png')")
    
    # Step 8: Recommendations
    print("\nStep 8: Disease Recommendations")
    print("-" * 70)
    print("Get treatment recommendations:")
    print("  from recommendation.recommender import Recommender")
    print("  recommender = Recommender()")
    print("  rec = recommender.get_recommendation('Tomato', 'Early_blight', 0.95)")
    print("  print(recommender.format_recommendation_text(rec))")
    
    # Step 9: Project structure
    print("\nStep 9: Project Structure")
    print("-" * 70)
    print("""
PlantGPT/
├── configs/             # Configuration files
│   └── config.yaml
├── models/              # Model architectures
│   ├── image_encoder.py
│   ├── image_diagnosis.py
│   └── losses.py
├── recommendation/      # Recommendation engine
│   └── recommender.py
├── dataset.py          # Dataset class
├── train.py            # Training script
├── evaluate.py         # Evaluation
├── explain.py          # Explainability
├── app.py              # FastAPI deployment
├── utils.py            # Utilities
├── requirements.txt    # Dependencies
├── README.md           # Documentation
└── PROJECT_SUMMARY.md  # This file
    """)
    
    # Resources
    print("\nResources & Documentation")
    print("="*70)
    print("📖 README.md - Complete documentation")
    print("📊 configs/config.yaml - Hyperparameter configuration")
    print("🎓 notebooks/PlantGPT_Complete_Workflow.ipynb - Example notebook")
    print("📋 PROJECT_SUMMARY.md - Project overview")
    print("💻 app.py - REST API documentation")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
