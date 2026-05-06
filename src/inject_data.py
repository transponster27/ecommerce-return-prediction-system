import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.config import TARGET, DROP_COLUMNS

def load_data(path):
    return pd.read_csv(path)

def inject_signal(df):
    score = (
        0.8 * (df["Discount_Applied"] > 20).astype(int)
        + 0.6 * (df["Product_Category"] == "Clothing").astype(int)
        + 0.5 * (df["Order_Quantity"] > 2).astype(int)
        + 0.4 * (df["Shipping_Method"] == "Standard").astype(int)
        + 0.3 * (df["User_Age"] < 25).astype(int)
    )

    noise = np.random.normal(0, 0.3, size=len(df))         #real-world variability
    prob = 1 / (1 + np.exp(-(score + noise)))               #the likelihood of a return

    df[TARGET] = (prob > 0.5).astype(int)                   #prob is greater than 0.5, the Return_Status is set to 1-returning
    return df

def clean_data(df):
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")
    return df

def split_data(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)  #return ratio is preserved in both splits