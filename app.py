"""
FastAPI Deployment for PlantGPT
REST API for serving image-based plant disease predictions
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
import torch
import cv2
import numpy as np
from pathlib import Path
import yaml
from PIL import Image
from io import BytesIO
from loguru import logger

from models.image_encoder import ImageEncoder
from models.image_diagnosis import ImageDiagnosisHead
from recommendation.recommender import Recommender


# Pydantic models
class PredictionResponse(BaseModel):
    plant: str
    disease: str
    confidence: float
    severity: str
    recommendation: str
    urgent_action: str


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    processing_time: float


class HealthResponse(BaseModel):
    status: str
    model_status: str
    device: str


# FastAPI app
app = FastAPI(
    title="PlantGPT",
    description="Image-Based Plant Disease Detection API",
    version="1.0.0"
)

# Global variables
device = None
image_encoder = None
diagnosis_head = None
recommender = None
config = None
class_names = None


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global device, image_encoder, diagnosis_head, recommender, config, class_names
    
    logger.info("Initializing PlantGPT API...")
    
    # Load configuration
    config_path = Path('configs/config.yaml')
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return
    
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load models
    try:
        model_config = config['model']
        
        # Image encoder
        image_encoder = ImageEncoder(
            model_name=model_config['image_encoder']['name'],
            embedding_dim=model_config['image_encoder']['embedding_dim'],
            pretrained=True
        ).to(device)
        image_encoder.eval()
        
        # Image-only diagnosis head
        head_config = model_config.get('diagnosis_head', {})
        diagnosis_head = ImageDiagnosisHead(
            embedding_dim=model_config['image_encoder']['embedding_dim'],
            num_plants=len(config['plants']),
            num_diseases=len(config['diseases']),
            dropout_rate=head_config.get('dropout_rate', 0.2)
        ).to(device)
        diagnosis_head.eval()
        
        # Load checkpoint if available
        checkpoint_path = Path(config['deployment']['model_path'])
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=device)
            image_encoder.load_state_dict(checkpoint['image_encoder'])
            if 'diagnosis_head' not in checkpoint:
                raise RuntimeError(
                    "Checkpoint uses the old format and does not contain an image-only diagnosis_head. "
                    "Retrain with the current image-only pipeline."
                )
            diagnosis_head.load_state_dict(checkpoint['diagnosis_head'])
            logger.info(f"Loaded checkpoint from {checkpoint_path}")
        else:
            logger.warning(f"No checkpoint found at {checkpoint_path}")
        
        # Initialize recommender
        recommender = Recommender(
            database_file=config['recommendation']['database_file']
        )
        
        # Get class names
        class_names = config['diseases']
        
        logger.info("Models loaded successfully")
    
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_status="loaded" if image_encoder is not None and diagnosis_head is not None else "not_loaded",
        device=str(device)
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """
    Predict disease for uploaded plant image
    
    Args:
        file: Plant image file
        
    Returns:
        Prediction with disease, confidence, and recommendation
    """
    try:
        # Read image
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert('RGB')
        
        # Preprocess
        image_array = np.array(image)
        h, w = image_array.shape[:2]
        
        # Resize
        if h > config['dataset']['image_size'] or w > config['dataset']['image_size']:
            scale = config['dataset']['image_size'] / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            image_array = cv2.resize(image_array, (new_w, new_h))
        
        # Normalize
        image_tensor = torch.tensor(image_array, dtype=torch.float32).permute(2, 0, 1)
        image_tensor = image_tensor / 255.0
        image_tensor = image_tensor.unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            image_embeddings = image_encoder(image_tensor)
            plant_logits, disease_logits, severity = diagnosis_head(image_embeddings)
        
        # Get predictions
        disease_pred = disease_logits.argmax(dim=1).item()
        confidence = torch.softmax(disease_logits, dim=1).max().item()
        severity_score = severity.item()
        
        # Parse disease name
        disease_name = class_names[disease_pred]
        parts = disease_name.split('___')
        plant = parts[0] if len(parts) > 0 else 'Unknown'
        disease = parts[1] if len(parts) > 1 else 'Unknown'
        
        # Get recommendation
        rec = recommender.get_recommendation(plant, disease, confidence)
        
        return PredictionResponse(
            plant=plant,
            disease=disease,
            confidence=float(confidence),
            severity=rec['severity'],
            recommendation=rec['disease_name'],
            urgent_action=rec['urgent_action']
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-predict")
async def batch_predict(files: List[UploadFile] = File(...)):
    """
    Predict disease for multiple images
    
    Args:
        files: List of plant image files
        
    Returns:
        List of predictions
    """
    predictions = []
    
    for file in files:
        try:
            # Read image
            contents = await file.read()
            image = Image.open(BytesIO(contents)).convert('RGB')
            
            # Preprocess
            image_array = np.array(image)
            h, w = image_array.shape[:2]
            
            if h > config['dataset']['image_size'] or w > config['dataset']['image_size']:
                scale = config['dataset']['image_size'] / max(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                image_array = cv2.resize(image_array, (new_w, new_h))
            
            image_tensor = torch.tensor(image_array, dtype=torch.float32).permute(2, 0, 1)
            image_tensor = image_tensor / 255.0
            image_tensor = image_tensor.unsqueeze(0).to(device)
            
            # Predict
            with torch.no_grad():
                image_embeddings = image_encoder(image_tensor)
                plant_logits, disease_logits, severity = diagnosis_head(image_embeddings)
            
            disease_pred = disease_logits.argmax(dim=1).item()
            confidence = torch.softmax(disease_logits, dim=1).max().item()
            
            disease_name = class_names[disease_pred]
            parts = disease_name.split('___')
            plant = parts[0]
            disease = parts[1]
            
            rec = recommender.get_recommendation(plant, disease, confidence)
            
            predictions.append(PredictionResponse(
                plant=plant,
                disease=disease,
                confidence=float(confidence),
                severity=rec['severity'],
                recommendation=rec['disease_name'],
                urgent_action=rec['urgent_action']
            ))
        
        except Exception as e:
            logger.error(f"Error processing {file.filename}: {e}")
            continue
    
    return BatchPredictionResponse(
        predictions=predictions,
        processing_time=0.0
    )


@app.get("/diseases")
async def get_diseases():
    """Get list of supported diseases"""
    return {
        "diseases": class_names,
        "total": len(class_names)
    }


@app.get("/config")
async def get_config():
    """Get model configuration"""
    return {
        "model": config['model'],
        "device": str(device),
        "num_diseases": len(class_names)
    }


if __name__ == "__main__":
    import uvicorn
    
    deployment_config = config['deployment']
    
    uvicorn.run(
        app,
        host=deployment_config['host'],
        port=deployment_config['port'],
        workers=deployment_config['workers'],
        log_level="info"
    )
