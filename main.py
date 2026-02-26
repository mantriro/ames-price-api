from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np

app= FastAPI(title= "Ames Price Predictor")

artifact = joblib.load("ames_price_model.joblib")
model = artifact["model"]
FEATURES = artifact["features"]
TARGET= artifact["target"]

class PredictRequest(BaseModel):
    overall_qual: int = Field(..., ge=1, le=10)
    gr_live_area: float= Field(..., gt=0)
    garage_cars: float= Field(..., ge=0)
    total_bsmt_sf: float= Field(..., ge=0)
    
@app.get("/health")
def health():
    return{"status":"ok", "target": TARGET, "features":FEATURES}
    
@app.post("/predict")
def predict(req: PredictRequest):
    #match training feature order
    x=np.array([[
        req.overall_qual,
        req.gr_live_area,
        req.garage_cars,
        req.total_bsmt_sf
    ]], dtype=float)
    
    pred_log= float(model.predict(x)[0])
    pred_price= float(np.exp(pred_log)) if TARGET=="log" else pred_log
    
    return{"predicted_price": pred_price, "predicted_log_price": pred_log}
    