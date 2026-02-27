
import time
import pickle
import numpy as np
from fastapi import FastAPI, Request
from pydantic import BaseModel

# Initialize app
app = FastAPI(
    title="HealthPulse No-Show Prediction API",
    description="Predict patient no-show risk",
    version="1.0.0"
)

# Loading model at startup
model = None
scaler = None
encoder = None
THRESHOLD = None

@app.on_event("startup")
def load_artifacts():
    global model, scaler, encoder, THRESHOLD
    
    with open("model/no_show_model.pkl", "rb") as f:
        model = pickle.load(f)
    
    with open("model/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    
    with open("model/encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    
    with open("model/threshold.pkl", "rb") as f:
        THRESHOLD = pickle.load(f)
    
    print("✓ Model loaded")

# Request schema
class AppointmentRequest(BaseModel):
    lead_time_days: int
    age: int
    insurance_type: str
    specialty: str
    clinic_assignment: str
    city: str
    day_of_week: int
    month: int
    day: int
    is_weekend: int
    hour: int
    patient_prior_appointments: int
    patient_prior_no_shows: float
    patient_historical_no_show_rate: float
    is_first_appointment: int

# Response schema
class PredictionResponse(BaseModel):
    no_show_probability: float
    risk_level: str
    will_no_show: bool
    threshold_used: float
    latency_ms: float

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict_no_show(appointment: AppointmentRequest):
    start = time.time()
    
    # Numeric features
    numeric_data = np.array([[
        appointment.lead_time_days,
        appointment.age,
        appointment.patient_prior_appointments,
        appointment.patient_prior_no_shows,
        appointment.hour,
        appointment.day_of_week,
        appointment.month,
        appointment.day
    ]])
    
    # Scale
    scaled_nums = scaler.transform(numeric_data)
    
    # Categorical features
    cat_data = np.array([[
        appointment.insurance_type,
        appointment.specialty,
        appointment.clinic_assignment,
        appointment.city
    ]])
    encoded_cats = encoder.transform(cat_data)
    
    # Binary features
    binary_features = np.array([[
        appointment.is_weekend,
        appointment.patient_historical_no_show_rate,
        appointment.is_first_appointment
    ]])
    
    # Combine and predict
    features = np.hstack([scaled_nums, binary_features, encoded_cats])
    probability = float(model.predict_proba(features)[0, 1])
    
    # Risk level
    if probability >= 0.5:
        risk_level = "HIGH"
    elif probability >= 0.35:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"
    
    latency = (time.time() - start) * 1000
    
    return PredictionResponse(
        no_show_probability=round(probability, 4),
        risk_level=risk_level,
        will_no_show=probability >= THRESHOLD,
        threshold_used=THRESHOLD,
        latency_ms=round(latency, 2)
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)