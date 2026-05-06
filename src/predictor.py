# import joblib
# import pandas as pd

# EXPECTED_COLUMNS = [
#     "Product_Price",
#     "Order_Quantity",
#     "User_Age",
#     "Discount_Applied",
#     "Product_Category",
#     "User_Gender",
#     "User_Location",
#     "Payment_Method",
#     "Shipping_Method",
# ]

# class ReturnPredictor:
#     def __init__(self, model_path: str):
#         self.model = joblib.load(model_path)

#     def predict(self, data: dict):
#         df = pd.DataFrame([data])

#         #Schema alignment
#         missing = set(EXPECTED_COLUMNS) - set(df.columns)
#         extra = set(df.columns) - set(EXPECTED_COLUMNS)

#         if missing:
#             raise ValueError(f"Missing fields: {missing}")

#         if extra:
#             df = df.drop(columns=list(extra))

#         df = df[EXPECTED_COLUMNS]

#         #Type safety to avoid sklearn crashes
#         df["Product_Price"] = df["Product_Price"].astype(float)
#         df["Discount_Applied"] = df["Discount_Applied"].astype(float)
#         df["Order_Quantity"] = df["Order_Quantity"].astype(int)
#         df["User_Age"] = df["User_Age"].astype(int)

#         #Model inference
#         prob = float(self.model.predict_proba(df)[0][1])   #calc prob of +returns

#         return {
#             "return_probability": round(prob, 4),
#             "will_return": prob >= 0.5,
#             "risk_level": self._risk(prob),
#         }

#     def _risk(self, prob):
#         if prob < 0.35:
#             return "low"
#         if prob < 0.65:
#             return "medium"
#         return "high"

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