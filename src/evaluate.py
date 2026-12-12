from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import yaml

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.ingest import load_dataset
from src.features import build_features, split_features_target

BASE = Path(__file__).resolve().parents[1]

def evaluate_model():

    with open(BASE / "src/config.yaml") as file:
        config = yaml.safe_load(file)

    df = load_dataset(BASE / config["data"]["raw_path"])
    data = build_features(df)

    X, y = split_features_target(data)

    split = int(len(X) * config["data"]["development_ratio"])

    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    output = BASE / "reproduced"
    output.mkdir(exist_ok=True)

    artifact = joblib.load(
        output / "smartmaint_model.pkl"
    )

    model = artifact["model"]
    threshold = artifact["threshold"]

    X_test = X_test[artifact["features"]]

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Average Precision": average_precision_score(
            y_test, probabilities
        )
    }

    results = pd.DataFrame(
        list(metrics.items()),
        columns=["Metric", "Score"]
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    failure_cost = artifact["failure_cost"]
    inspection_cost = artifact["inspection_cost"]

    baseline_cost = (fn + tp) * failure_cost

    ai_cost = (
        fn * failure_cost
        + (fp + tp) * inspection_cost
    )

    results.to_csv(
        output / "final_metrics.csv",
        index=False
    )

    print(results.to_string(index=False))
    print("Threshold:", threshold)
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)
    print("Baseline Cost:", baseline_cost)
    print("AI Cost:", ai_cost)
    print("Simulated Savings:", baseline_cost - ai_cost)

if __name__ == "__main__":
    evaluate_model()
