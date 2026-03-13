from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b4
from torchvision import transforms
from PIL import Image
import io
import uvicorn
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CLASSES = [
    'Shikara', 'Kapitta', 'Katakamukhaha', 'Soochi', 'Chandrakala',
    'Padmakosha', 'Sarpasheeshaha', 'Mrughasheeha', 'Sihamukhaha', 'Kangoola',
    'Pataka', 'Alapadma', 'Chatura', 'Bramhara', 'Hamsasya', 'Hamsapashakaha',
    'Shandamshu', 'Samadamaso', 'Mukula', 'Tamrachooda', 'Trishoola', 'Tripataka',
    'Ardhapataka', 'Kartarimukhaha', 'Mayura', 'Ardhachandra', 'Arala',
    'Shukatundakaha', 'Mushti'
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
transform = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan function to manage startup and shutdown events.
    Loads the PyTorch model and transforms into memory once during startup.
    """
    global model, transform
    logger.info("Initializing application resources...")
    try:
        # Initialize model architecture
        model_temp = efficientnet_b4()
        model_temp.classifier[1] = nn.Linear(model_temp.classifier[1].in_features, len(CLASSES))
        
        # Load weights
        model_temp.load_state_dict(torch.load("mudra_Model_35.pth", map_location=device))
        model = model_temp.to(device)
        model.eval()

        # Define transformations
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        logger.info(f"Model and transforms loaded successfully on {device}.")
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise RuntimeError("Failed to load the model during startup") from e
    
    yield
    
    # Cleanup resources on shutdown
    logger.info("Cleaning up application resources...")
    model = None
    transform = None

app = FastAPI(
    title="Mudra Detection API",
    description="API for detecting Mudras from images using a trained PyTorch EfficientNet B4 model.",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class HealthResponse(BaseModel):
    status: str
    device: str

class PredictResponse(BaseModel):
    predicted_class: str
    confidence: float

@app.get("/health", response_model=HealthResponse, tags=["Diagnostics"])
def health_check():
    """
    Health check endpoint to verify that the API is up and the model is loaded.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not initialized")
    return HealthResponse(status="ok", device=str(device))

@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(file: UploadFile = File(...)):
    """
    Prediction endpoint that accepts an image file and returns the predicted mudra class and confidence level.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image")
    
    try:
        # Read file contents into memory
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        
        # Apply transforms and prepare the image tensor
        img_t = transform(image).unsqueeze(0).to(device)
        
        # Run model inference
        with torch.no_grad():
            outputs = model(img_t)
            probs = torch.softmax(outputs, dim=1)
            confidence, pred = torch.max(probs, 1)
            
        return PredictResponse(
            predicted_class=CLASSES[pred.item()],
            confidence=round(confidence.item(), 4)
        )
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error during prediction")

if __name__ == "__main__":
    # For local development
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
