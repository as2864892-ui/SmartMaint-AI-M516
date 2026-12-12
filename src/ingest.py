from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]

def load_dataset(path=None):
    if path is None:
        path = BASE / "ai4i2020.csv"

    df = pd.read_csv(path)

    required = [
        "UDI",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isnull().any().any():
        raise ValueError("Missing values detected")

    if not df["Machine failure"].isin([0, 1]).all():
        raise ValueError("Invalid target values")

    if not df["Type"].isin(["L", "M", "H"]).all():
        raise ValueError("Invalid product category")

    df = df.sort_values("UDI")
    df = df.drop_duplicates(subset=["UDI"])
    df = df.reset_index(drop=True)

    return df

if __name__ == "__main__":
    df = load_dataset()
    print("Dataset loaded successfully")
    print("Dataset shape:", df.shape)
