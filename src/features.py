import numpy as np

def build_features(df):

    data = df.copy()

    data = data.drop(columns=[
        "UDI",
        "Product ID",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ], errors="ignore")

    data["Type"] = data["Type"].map({
        "L": 0,
        "M": 1,
        "H": 2
    })

    data["Temperature_difference"] = (
        data["Process temperature [K]"]
        - data["Air temperature [K]"]
    )

    data["Mechanical_power_W"] = (
        data["Torque [Nm]"]
        * data["Rotational speed [rpm]"]
        * 2 * np.pi / 60
    )

    data["Wear_torque_interaction"] = (
        data["Tool wear [min]"]
        * data["Torque [Nm]"]
    )

    data.columns = data.columns.str.replace(
        r"[\[\]<>]", "", regex=True
    )

    return data

def split_features_target(data):
    X = data.drop(columns=["Machine failure"])
    y = data["Machine failure"]
    return X, y
