import joblib
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score
from src.inject_data import load_data, clean_data, split_data, inject_signal
from src.preprocessing import build_preprocessor
from src.features import FeatureEngineer

def train():
    df = load_data("data/dataset.csv")
    df = clean_data(df)
    df = inject_signal(df)

    print("Shape:", df.shape)
    print("Return rate:", df["Return_Status"].mean())

    X_train, X_test, y_train, y_test = split_data(df)

    #preprocessor + classifier into one object
    model = Pipeline([
        ("feature_engineering", FeatureEngineer()),
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=200,   # 200 trees — good balance of accuracy vs speed
            max_depth=10,       # limit depth to reduce overfitting
            class_weight="balanced",  # handles class imbalance automatically
            random_state=42,          #reproducibility
            n_jobs=-1,          # use all CPU cores
        )),
    ])

    #CV for training data
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc") #5 is reliable
    print(f"CV ROC-AUC: {cv.mean():.4f}")

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, preds))
    print("ROC AUC:", roc_auc_score(y_test, probs))

    #save model
    joblib.dump(model, "model.pkl")
    print("Model saved.")

if __name__ == "__main__":
    train()

#python -m src.train