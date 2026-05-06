from fastapi import FastAPI, HTTPException
from src.schema import OrderInput, PredictResponse
from src.predictor import ReturnPredictor
import traceback

app = FastAPI(
    title="Return Prediction API",
    description="Predicts whether an e-commerce order will be returned.",
    version="1.0.0",
)
try:
    predictor = ReturnPredictor("model.pkl")    #wrapper func
except Exception as e:
    raise RuntimeError(f"Failed to load model: {e}")

@app.get("/")
def root():
    return {"message": "Return Prediction API is running"}

@app.get("/health")                     #simple API liveness check
def health():
    return {"status": "ok", "model": "Random Forest V1"}

@app.post("/predict", response_model=PredictResponse)    #tells FastAPI to validate the API's response against the PredictResponse Pydantic model
def predict(order: OrderInput):                         #Accept one order, parsed and validated by FastAPI, return return probability + risk label
    try:
        result = predictor.predict(order.model_dump())          #converts the validated OrderInput object into a dictionary, passed to the predictor to get the prediction result.

        return PredictResponse(**result)                        #takes the dictionary output from predictor.predict and constructs a PredictResponse object, which FastAPI then serializes into a JSON response.

    except Exception as e:
        traceback.print_exc()  # full stack trace in terminal
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


#uvicorn api.main:app --reload --port 8000
#http://127.0.0.1:8000/docs