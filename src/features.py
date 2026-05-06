# from sklearn.pipeline import Pipeline
# from sklearn.compose import ColumnTransformer
# from sklearn.preprocessing import OneHotEncoder, StandardScaler
# from sklearn.impute import SimpleImputer
# from config import *

# def build_preprocessor() -> ColumnTransformer:
    
#     num_pipeline = Pipeline([
#         ("imputer", SimpleImputer(strategy="median")), #fill missing values
#         ("scaler", StandardScaler())                 #scale to zero-mean
#     ])

#     cat_pipeline = Pipeline([
#         ("imputer", SimpleImputer(strategy="most_frequent")), #fill missing values with most common cat
#         ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))   #0/1 binary col, ignores unseen cats
#     ])

#     preprocessor = ColumnTransformer([
#         ("num", num_pipeline, NUM_FEATURES),
#         ("cat", cat_pipeline, CAT_FEATURES)
#     ])

#     return preprocessor

from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X["price_per_unit"] = X["Product_Price"] / (X["Order_Quantity"] + 1e-6)   # avoid /0
        X["discount_ratio"] = X["Discount_Applied"] / (X["Product_Price"] + 1e-6)
        X["actual_price"] = X["Product_Price"] - X["Discount_Applied"]

        X["is_high_discount"] = (X["Discount_Applied"] > 20).astype(int)
        X["is_bulk_order"] = (X["Order_Quantity"] > 2).astype(int)
        X["is_young_user"] = (X["User_Age"] < 25).astype(int)

        return X