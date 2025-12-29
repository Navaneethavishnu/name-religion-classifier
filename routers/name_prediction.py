from fastapi import APIRouter, HTTPException, Query
from services.name_prediction_model import classifier

router = APIRouter(
    prefix="/prediction",
    tags=["Prediction"]
)

@router.get("/name")
def predict_name(name: str, threshold: float = Query(0.5, ge=0.5, le=0.9)):
    if not name:
        raise HTTPException(status_code=400, detail="Name is required")
    
    result = classifier.predict_with_threshold(name, threshold)
    return {
        "name": name,
        "predicted_religion": result["predicted_religion"],
        "confidence": result["confidence"]
    }
