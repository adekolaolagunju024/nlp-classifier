"""
FastAPI inference endpoint for NLP classifier.
Serves both traditional ML and zero-shot predictions.
Author: Adekola Olagunju
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
from typing import Optional
from src.classifier import NLPClassifier
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="NLP Text Classifier API",
    description="Production NLP classification — spaCy + TF-IDF + SVM with zero-shot fallback",
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Load model on startup
classifier: Optional[NLPClassifier] = None

@app.on_event("startup")
async def load_model():
    global classifier
    try:
        classifier = NLPClassifier.load("models/svm_classifier.pkl")
        logger.info("NLP classifier loaded successfully")
    except FileNotFoundError:
        logger.warning("No saved model found. Train the model first: python -m src.classifier")


class ClassifyRequest(BaseModel):
    texts: list[str]

    @validator("texts")
    def texts_not_empty(cls, v):
        if not v:
            raise ValueError("texts list cannot be empty")
        if len(v) > 100:
            raise ValueError("Maximum 100 texts per request")
        return v

class PredictionResult(BaseModel):
    text: str
    label: str
    confidence: float

class ClassifyResponse(BaseModel):
    predictions: list[PredictionResult]
    model: str
    count: int


@app.post("/classify", response_model=ClassifyResponse)
async def classify(request: ClassifyRequest):
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")
    predictions = classifier.predict(request.texts)
    return ClassifyResponse(
        predictions=[PredictionResult(**p) for p in predictions],
        model="tfidf-svm",
        count=len(predictions),
    )


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": classifier is not None,
        "version": "1.0.0",
    }


@app.get("/classes")
async def get_classes():
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"classes": classifier.label_encoder.classes_.tolist()}
