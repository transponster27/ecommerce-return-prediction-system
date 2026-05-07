from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        #Price-based features
        X["price_per_unit"] = X["Product_Price"] / (X["Order_Quantity"] + 1e-6)   # avoid /0
        X["discount_ratio"] = X["Discount_Applied"] / (X["Product_Price"] + 1e-6)
        X["actual_price"] = X["Product_Price"] - X["Discount_Applied"]
        #Behavioral flags
        X["is_high_discount"] = (X["Discount_Applied"] > 20).astype(int)
        X["is_bulk_order"] = (X["Order_Quantity"] > 2).astype(int)
        X["is_young_user"] = (X["User_Age"] < 25).astype(int)

        return X