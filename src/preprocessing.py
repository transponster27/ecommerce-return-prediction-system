# import pandas as pd
# from sklearn.model_selection import train_test_split
# from config import *

# def load_data(path):
#     df = pd.read_csv(path)
#     return df

# def clean_data(df):
#     missing_cols = [col for col in DROP_COLUMNS if col not in df.columns]
#     if missing_cols:
#         print(f"Warning: Missing columns: {missing_cols}")
#     df = df.drop(columns=DROP_COLUMNS, errors="ignore")
#     #df = df['Return_Reason'].fillna('No Return', inplace=True)
#     #df = df['Days_to_Return'].fillna(dataset['Days_to_Return'].median(), inplace=True) #extreme values

#     df[TARGET] = df[TARGET].map({"Returned": 1, "Not Returned": 0}) #string labels to integers

#     if df[TARGET].isna().any():
#         raise ValueError(
#             f"Unexpected values in '{TARGET}'. "
#             "Expected 'Returned' or 'Not Returned'."
#         )

#     return df

# def split_data(df: pd.DataFrame):
#     X = df.drop(columns=[TARGET])
#     y = df[TARGET]

#     return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)   #return ratio is preserved in both splits

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from src.config import NUM_FEATURES, CAT_FEATURES

def build_preprocessor():

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),    #fill missing values
        ("scaler", StandardScaler())                      #scale to zero-mean
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),           #fill missing values with most common cat
        ("encoder", OneHotEncoder(handle_unknown="ignore"))             #0/1 binary col, ignores unseen cats    
    ])

    return ColumnTransformer([
        ("num", num_pipeline, NUM_FEATURES),
        ("cat", cat_pipeline, CAT_FEATURES)
    ])