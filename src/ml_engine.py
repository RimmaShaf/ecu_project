import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from src.data_pipeline import load_and_audit_data

# Exact column names from WF_Data_V3.csv — order here is the inference contract
# RF_RBR is a 4-class categorical; RBR_F1 is the continuous burn severity ratio used for regression
FEATURES: list[str] = ["Elev", "SDI", "Asp", "Slope", "AT", "WS", "TPI", "TWI", "KBDI", "YSLB"]
TARGET: str = "RBR_F1"

SCHEMA_PATH = "models/feature_schema.json"
MODEL_PATH = "models/bushfire_model.joblib"


def train_and_export_model(data_filepath: str) -> None:
    df, audit = load_and_audit_data(data_filepath)
    print(f"Audit: {audit}")

    # Write the schema first — schema drives training, not the other way around
    with open(SCHEMA_PATH, "w") as f:
        json.dump(FEATURES, f)
    print(f"Schema saved → {SCHEMA_PATH}")

    X = df[FEATURES]
    y = df[TARGET]

    # Split before training so metrics reflect performance on unseen data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"R²:  {r2_score(y_test, y_pred):.4f}")
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.4f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    train_and_export_model("data/WF_Data_V3.csv")
