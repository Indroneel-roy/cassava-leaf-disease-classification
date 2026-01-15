# ============================================================
# Cassava Disease Detection API - EXACT MATCH TO TRAINING MODEL
# Run: uvicorn backend:app --reload --port 8000
# ============================================================

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import timm
import io
import os

# ============================================================
# CONFIGURATION
# ============================================================

# Disease Classes
CLASSES = {
    0: 'Cassava Bacterial Blight (CBB)',
    1: 'Cassava Brown Streak Disease (CBSD)',
    2: 'Cassava Green Mottle (CGM)',
    3: 'Cassava Mosaic Disease (CMD)',
    4: 'Healthy'
}

# Disease Information
DISEASE_INFO = {
    0: {'symptoms': 'Water-soaked lesions, wilting, angular leaf spots', 'severity': 'High'},
    1: {'symptoms': 'Brown streaks on stems, chlorotic patterns', 'severity': 'High'},
    2: {'symptoms': 'Green mottling, distorted leaves', 'severity': 'Medium'},
    3: {'symptoms': 'Mosaic patterns, leaf distortion', 'severity': 'High'},
    4: {'symptoms': 'No disease symptoms', 'severity': 'None'}
}

# Model Settings (match your training config)
MODEL_PATH = 'best_vit_model_modified.pth'
MODEL_NAME = 'vit_base_patch16_224'
NUM_CLASSES = 5
DROPOUT_RATE = 0.5
DROP_PATH_RATE = 0.1  # Adjust if different in your training

# Upload Settings
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

# ============================================================
# MODEL DEFINITION - EXACT MATCH TO YOUR TRAINING CODE
# ============================================================

class CassavaViT(nn.Module):
    """
    Enhanced ViT with multiple regularization techniques:
    1. Higher dropout (0.5)
    2. Drop path (stochastic depth)
    3. Two-layer classifier head
    """
    def __init__(self, model_name=MODEL_NAME, num_classes=NUM_CLASSES, 
                 pretrained=False, drop_path_rate=DROP_PATH_RATE):
        super(CassavaViT, self).__init__()
        
        # Load ViT with drop path (randomly drops transformer blocks)
        self.model = timm.create_model(
            model_name, 
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=drop_path_rate  # Stochastic depth
        )
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            n_features = self.model(dummy_input).shape[1]
        
        # Two-layer classifier with stronger dropout
        self.classifier = nn.Sequential(
            nn.Linear(n_features, 512),      # Intermediate layer
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),        # 0.5 dropout
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        features = self.model(x)
        return self.classifier(features)

# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(title="Cassava Disease Detection API", version="1.0")

# CORS - Allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
model = None
device = None
transform = None

# ============================================================
# LOAD MODEL ON STARTUP
# ============================================================

@app.on_event("startup")
async def startup():
    global model, device, transform
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*50}")
    print(f"🚀 Starting API on {device}")
    print(f"📁 Looking for model: {MODEL_PATH}")
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found!")
        print(f"📂 Current directory: {os.getcwd()}")
        print(f"⚠️  Predictions will fail until model is loaded\n")
        return
    
    try:
        # Initialize model (same as training)
        model = CassavaViT(
            model_name=MODEL_NAME,
            num_classes=NUM_CLASSES,
            pretrained=False,
            drop_path_rate=DROP_PATH_RATE
        )
        
        # Load checkpoint with weights_only=False for PyTorch 2.6+
        print(f"📥 Loading checkpoint...")
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()  # Set to evaluation mode (disables dropout)
        
        # Setup transforms (same as training)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        print(f"✅ Model loaded successfully!")
        print(f"📊 Validation Accuracy: {checkpoint.get('val_acc', 0):.2f}%")
        print(f"🎯 Model: {MODEL_NAME}")
        print(f"🔢 Classes: {NUM_CLASSES}")
        print(f"{'='*50}\n")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}\n")
        import traceback
        traceback.print_exc()

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def check_model():
    """Check if model is loaded"""
    if model is None:
        raise HTTPException(503, f"Model not loaded. Check if '{MODEL_PATH}' exists.")

def validate_image(file_content):
    """Validate and open image"""
    # Check size
    if len(file_content) > MAX_FILE_SIZE:
        raise HTTPException(400, "File too large (max 10MB)")
    
    # Open image
    try:
        img = Image.open(io.BytesIO(file_content)).convert('RGB')
    except:
        raise HTTPException(400, "Invalid image file")
    
    # Check dimensions
    if img.size[0] > 4000 or img.size[1] > 4000:
        raise HTTPException(400, "Image too large (max 4000x4000)")
    
    if img.size[0] < 50 or img.size[1] < 50:
        raise HTTPException(400, "Image too small (min 50x50)")
    
    return img

# ============================================================
# API ENDPOINTS
# ============================================================

@app.get("/")
def home():
    """API home"""
    return {
        "name": "Cassava Disease Detection API",
        "status": "running",
        "model_loaded": model is not None,
        "device": str(device),
        "model_info": {
            "architecture": MODEL_NAME,
            "classes": NUM_CLASSES,
            "dropout": DROPOUT_RATE,
            "drop_path": DROP_PATH_RATE
        }
    }

@app.get("/health")
def health():
    """Health check"""
    return {
        "status": "healthy" if model else "degraded",
        "model_loaded": model is not None,
        "model_exists": os.path.exists(MODEL_PATH)
    }

@app.get("/classes")
def get_classes():
    """Get disease classes"""
    return {
        "classes": CLASSES, 
        "info": DISEASE_INFO,
        "total": len(CLASSES)
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict disease from image"""
    
    check_model()
    
    # Validate file type
    if file.content_type not in ["image/jpeg", "image/jpg", "image/png"]:
        raise HTTPException(400, "Only JPG/PNG images allowed")
    
    try:
        # Load and validate image
        content = await file.read()
        image = validate_image(content)
        
        # Transform and predict
        img_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(img_tensor)
            probs = F.softmax(output, dim=1)[0]
            pred_class = probs.argmax().item()
            confidence = probs[pred_class].item()
        
        # Build response
        result = {
            "success": True,
            "prediction": {
                "class_id": pred_class,
                "class_name": CLASSES[pred_class],
                "confidence": round(confidence * 100, 2),
                "is_healthy": pred_class == 4
            },
            "all_probabilities": {
                CLASSES[i]: round(float(probs[i]) * 100, 2)
                for i in range(len(CLASSES))
            },
            "disease_info": DISEASE_INFO[pred_class],
            "metadata": {
                "filename": file.filename,
                "image_size": image.size
            }
        }
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {str(e)}")

@app.post("/predict-batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    """Predict multiple images (max 10)"""
    
    check_model()
    
    if len(files) > 10:
        raise HTTPException(400, "Max 10 images per batch")
    
    if len(files) == 0:
        raise HTTPException(400, "No files provided")
    
    results = []
    
    for idx, file in enumerate(files):
        try:
            # Validate file type
            if file.content_type not in ["image/jpeg", "image/jpg", "image/png"]:
                results.append({
                    "filename": file.filename,
                    "success": False,
                    "error": "Invalid file type (JPG/PNG only)"
                })
                continue
            
            # Load and predict
            content = await file.read()
            image = validate_image(content)
            img_tensor = transform(image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(img_tensor)
                probs = F.softmax(output, dim=1)[0]
                pred_class = probs.argmax().item()
                confidence = probs[pred_class].item()
            
            results.append({
                "filename": file.filename,
                "success": True,
                "prediction": {
                    "class_id": pred_class,
                    "class_name": CLASSES[pred_class],
                    "confidence": round(confidence * 100, 2),
                    "is_healthy": pred_class == 4
                }
            })
            
        except HTTPException as he:
            results.append({
                "filename": file.filename,
                "success": False,
                "error": he.detail
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "success": False,
                "error": str(e)
            })
    
    # Summary
    successful = sum(1 for r in results if r.get("success"))
    
    return {
        "success": True,
        "total": len(results),
        "successful": successful,
        "failed": len(results) - successful,
        "results": results
    }

# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":
    import uvicorn
    print("🌿 Cassava Disease Detection API")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)