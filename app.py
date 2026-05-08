# ============================================================
# Loan Default Prediction - FastAPI REST API
# Section 2: MLOps using FastAPI (REST API Deployment)
# ============================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os

# ---- Load the trained model ----
MODEL_PATH = "outputs/loan-default-best-model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
print(f"✅ Model loaded successfully from {MODEL_PATH}")

# ---- Initialize FastAPI App ----
app = FastAPI(
    title="Loan Default Prediction API",
    description="""
    A production-ready REST API for predicting loan default risk.
    
    Built with FastAPI and Scikit-learn Decision Tree Classifier.
    
    - *Input*: Borrower details (income, credit history, loan amount, etc.)
    - *Output*: Default prediction (0 = Non-Default, 1 = Default) with probabilities
    """,
    version="1.0.0"
)

# ---- Feature order (must match training data exactly) ----
FEATURE_ORDER = [
    'year', 'loan_limit', 'Gender', 'approv_in_adv', 'loan_type',
    'loan_purpose', 'Credit_Worthiness', 'open_credit', 'business_or_commercial',
    'loan_amount', 'rate_of_interest', 'Interest_rate_spread', 'Upfront_charges',
    'term', 'Neg_ammortization', 'interest_only', 'lump_sum_payment',
    'property_value', 'construction_type', 'occupancy_type', 'Secured_by',
    'total_units', 'income', 'credit_type', 'Credit_Score',
    'co-applicant_credit_type', 'age', 'submission_of_application',
    'LTV', 'Region', 'Security_Type', 'dtir1'
]

# ============================================================
# INPUT SCHEMA (Pydantic)
# ============================================================
class LoanInput(BaseModel):
    year: float = Field(..., description="Year of loan application", example=2019)
    loan_limit: float = Field(..., description="Loan limit category (encoded: 0=cf, 1=ncf)", example=0)
    Gender: float = Field(..., description="Gender (encoded: 0=Female, 1=Joint, 2=Male, 3=Sex Not Available)", example=2)
    approv_in_adv: float = Field(..., description="Approved in advance (encoded: 0=nopre, 1=pre)", example=1)
    loan_type: float = Field(..., description="Loan type (encoded: 0=type1, 1=type2, 2=type3)", example=0)
    loan_purpose: float = Field(..., description="Loan purpose (encoded: 0=p1, 1=p2, 2=p3, 3=p4)", example=0)
    Credit_Worthiness: float = Field(..., description="Credit worthiness (encoded: 0=l1, 1=l2)", example=0)
    open_credit: float = Field(..., description="Open credit (encoded: 0=nopc, 1=opc)", example=0)
    business_or_commercial: float = Field(..., description="Business/commercial (encoded: 0=b/c, 1=nob/c)", example=1)
    loan_amount: float = Field(..., description="Loan amount in dollars", example=116500)
    rate_of_interest: float = Field(..., description="Rate of interest", example=4.5)
    Interest_rate_spread: float = Field(..., description="Interest rate spread", example=0.2)
    Upfront_charges: float = Field(..., description="Upfront charges", example=595.0)
    term: float = Field(..., description="Loan term in months", example=360)
    Neg_ammortization: float = Field(..., description="Negative amortization (encoded: 0=neg_amm, 1=not_neg)", example=1)
    interest_only: float = Field(..., description="Interest only (encoded: 0=int_only, 1=not_int)", example=1)
    lump_sum_payment: float = Field(..., description="Lump sum payment (encoded: 0=lpsm, 1=not_lpsm)", example=1)
    property_value: float = Field(..., description="Property value in dollars", example=508000)
    construction_type: float = Field(..., description="Construction type (encoded: 0=mh, 1=sb)", example=1)
    occupancy_type: float = Field(..., description="Occupancy type (encoded: 0=ir, 1=pr, 2=sr)", example=1)
    Secured_by: float = Field(..., description="Secured by (encoded: 0=home, 1=land)", example=0)
    total_units: float = Field(..., description="Total units (encoded: 0=1U, 1=2U, 2=3U, 3=4U)", example=0)
    income: float = Field(..., description="Borrower income", example=9480)
    credit_type: float = Field(..., description="Credit type (encoded: 0=CIB, 1=CRIF, 2=EQUI, 3=EXP)", example=3)
    Credit_Score: float = Field(..., description="Credit score", example=758)
    co_applicant_credit_type: float = Field(..., alias="co-applicant_credit_type", description="Co-applicant credit type (encoded: 0=CIB, 1=EXP)", example=0)
    age: float = Field(..., description="Age group (encoded: 0=<25, 1=25-34, 2=35-44, 3=45-54, 4=55-64, 5=65-74, 6=>74)", example=1)
    submission_of_application: float = Field(..., description="Submission of application (encoded: 0=not_inst, 1=to_inst)", example=1)
    LTV: float = Field(..., description="Loan to Value ratio", example=80.0)
    Region: float = Field(..., description="Region (encoded: 0=North, 1=North-East, 2=central, 3=south)", example=3)
    Security_Type: float = Field(..., description="Security type (encoded: 0=Indriect, 1=direct)", example=1)
    dtir1: float = Field(..., description="Debt to income ratio", example=45.0)

    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "year": 2019, "loan_limit": 0, "Gender": 2, "approv_in_adv": 1,
                "loan_type": 0, "loan_purpose": 0, "Credit_Worthiness": 0,
                "open_credit": 0, "business_or_commercial": 1, "loan_amount": 116500,
                "rate_of_interest": 4.5, "Interest_rate_spread": 0.2,
                "Upfront_charges": 595.0, "term": 360, "Neg_ammortization": 1,
                "interest_only": 1, "lump_sum_payment": 1, "property_value": 508000,
                "construction_type": 1, "occupancy_type": 1, "Secured_by": 0,
                "total_units": 0, "income": 9480, "credit_type": 3,
                "Credit_Score": 758, "co-applicant_credit_type": 0, "age": 1,
                "submission_of_application": 1, "LTV": 80.0, "Region": 3,
                "Security_Type": 1, "dtir1": 45.0
            }
        }

# ============================================================
# OUTPUT SCHEMA (Pydantic)
# ============================================================
class LoanOutput(BaseModel):
    prediction: int = Field(..., description="0 = Non-Default, 1 = Default")
    prediction_label: str = Field(..., description="Human-readable prediction")
    probability_non_default: float = Field(..., description="Probability of non-default")
    probability_default: float = Field(..., description="Probability of default")

class ErrorResponse(BaseModel):
    error: str = Field(..., description="Error message")

# ============================================================
# API ENDPOINTS
# ============================================================

# ---- Root Endpoint ----
@app.get("/", tags=["General"])
def root():
    return {
        "message": "Loan Default Prediction API is running!",
        "version": "1.0.0",
        "model": "Decision Tree Classifier",
        "endpoints": {
            "docs": "/docs",
            "predict": "/predict",
            "health": "/health"
        }
    }

# ---- Health Check Endpoint ----
@app.get("/health", tags=["General"])
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_type": str(type(model)._name_),
        "expected_features": len(FEATURE_ORDER)
    }

# ---- Prediction Endpoint ----
@app.post("/predict", response_model=LoanOutput, tags=["Prediction"])
def predict(data: LoanInput):
    try:
        # Convert input to dict using aliases to handle 'co-applicant_credit_type'
        input_dict = data.model_dump(by_alias=True)

        # Build feature array in exact training order
        input_array = np.array([[input_dict[feature] for feature in FEATURE_ORDER]])

        # Make prediction
        prediction = model.predict(input_array)[0]
        probabilities = model.predict_proba(input_array)[0]

        return LoanOutput(
            prediction=int(prediction),
            prediction_label="Default" if prediction == 1 else "Non-Default",
            probability_non_default=round(float(probabilities[0]), 4),
            probability_default=round(float(probabilities[1]), 4)
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ---- Batch Prediction Endpoint ----
@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(data_list: list[LoanInput]):
    try:
        results = []
        for data in data_list:
            input_dict = data.model_dump(by_alias=True)
            input_array = np.array([[input_dict[feature] for feature in FEATURE_ORDER]])

            prediction = model.predict(input_array)[0]
            probabilities = model.predict_proba(input_array)[0]

            results.append({
                "prediction": int(prediction),
                "prediction_label": "Default" if prediction == 1 else "Non-Default",
                "probability_non_default": round(float(probabilities[0]), 4),
                "probability_default": round(float(probabilities[1]), 4)
            })

        return {"predictions": results, "count": len(results)}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))