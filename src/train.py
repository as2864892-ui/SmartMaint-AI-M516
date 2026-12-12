from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import yaml

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import confusion_matrix

from src.ingest import load_dataset
from src.features import build_features, split_features_target

BASE = Path(__file__).resolve().parents[1]

def train_model():

    with open(BASE / "src/config.yaml") as file:
        config = yaml.safe_load(file)

    df = load_dataset(BASE / config["data"]["raw_path"])
    data = build_features(df)

    X, y = split_features_target(data)

    split = int(len(X) * config["data"]["development_ratio"])

    X_dev = X.iloc[:split]
    y_dev = y.iloc[:split]

    params = config["model"]

    def create_model():
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            class_weight=params["class_weight"],
            random_state=params["random_state"],
            n_jobs=-1
        )

    tscv = TimeSeriesSplit(
        n_splits=config["validation"]["n_splits"]
    )

    actual = []
    probabilities = []

    for tr, va in tscv.split(X_dev):

        model = create_model()

        model.fit(
            X_dev.iloc[tr],
            y_dev.iloc[tr]
        )

        probabilities.extend(
            model.predict_proba(X_dev.iloc[va])[:, 1]
        )

        actual.extend(y_dev.iloc[va])

    actual = np.array(actual)
    probabilities = np.array(probabilities)

    failure_cost = config["business"]["failure_cost_eur"]
    inspection_cost = config["business"]["inspection_cost_eur"]

    results = []

    for threshold in np.linspace(0, 1, 101):

        predicted = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        cost = fn * failure_cost + (fp + tp) * inspection_cost

        results.append({
            "Threshold": threshold,
            "Estimated_Cost": cost
        })

    threshold_df = pd.DataFrame(results)

    threshold = float(
        threshold_df.loc[
            threshold_df["Estimated_Cost"].idxmin(),
            "Threshold"
        ]
    )

    model = create_model()
    model.fit(X_dev, y_dev)

    output = BASE / "reproduced"
    output.mkdir(exist_ok=True)

    joblib.dump({
        "model": model,
        "features": list(X.columns),
        "model_name": params["name"],
        "threshold": threshold,
        "failure_cost": failure_cost,
        "inspection_cost": inspection_cost
    }, output / "smartmaint_model.pkl")

    threshold_df.to_csv(
        output / "threshold_results.csv",
        index=False
    )

    print("Model training completed")
    print("Development records:", len(X_dev))
    print("Selected threshold:", threshold)
    print("Reproduced model saved successfully")

if __name__ == "__main__":
    train_model()
