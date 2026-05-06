import joblib
import pandas as pd

class ReturnPredictor:

    def __init__(self, model_path: str):
        self.model = joblib.load(model_path)

    def predict(self, data: dict):
        df = pd.DataFrame([data])
        prob = float(self.model.predict_proba(df)[0][1])

        return {
            "return_probability": round(prob, 4),
            "will_return": prob >= 0.5,
            "risk_level": self._risk(prob),
        }

    def _risk(self, prob):
        if prob < 0.35: return "low"
        if prob < 0.65: return "medium"
        return "high"