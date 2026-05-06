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