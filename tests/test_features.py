import numpy as np
import pandas as pd

from src.ingest import load_dataset
from src.features import build_features, split_features_target

def test_dataset_shape():
    df = load_dataset()
    assert df.shape == (10000, 14)

def test_missing_values():
    df = load_dataset()
    assert df.isnull().sum().sum() == 0

def test_unique_records():
    df = load_dataset()
    assert df["UDI"].is_unique

def test_feature_count():
    data = build_features(load_dataset())
    X, y = split_features_target(data)
    assert X.shape[1] == 9
    assert len(X) == len(y)

def test_target_leakage():
    data = build_features(load_dataset())
    X, y = split_features_target(data)

    excluded = [
        "UDI", "Product ID", "Machine failure",
        "TWF", "HDF", "PWF", "OSF", "RNF"
    ]

    assert not any(c in X.columns for c in excluded)

def test_temperature_difference():
    data = build_features(load_dataset())

    expected = (
        data["Process temperature K"]
        - data["Air temperature K"]
    )

    assert np.allclose(
        data["Temperature_difference"],
        expected
    )

def test_mechanical_power():
    data = build_features(load_dataset())

    expected = (
        data["Torque Nm"]
        * data["Rotational speed rpm"]
        * 2 * np.pi / 60
    )

    assert np.allclose(
        data["Mechanical_power_W"],
        expected
    )

def test_wear_torque_interaction():
    data = build_features(load_dataset())

    expected = (
        data["Tool wear min"] * data["Torque Nm"]
    )

    assert np.allclose(
        data["Wear_torque_interaction"],
        expected
    )

def test_product_encoding():
    data = build_features(load_dataset())
    assert data["Type"].isin([0, 1, 2]).all()

def test_feature_names():
    data = build_features(load_dataset())

    assert not any(
        char in column
        for column in data.columns
        for char in "[]<>"
    )
