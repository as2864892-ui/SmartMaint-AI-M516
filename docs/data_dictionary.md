# SmartMaint AI – Data Dictionary

## Dataset Overview

Source: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository.

The dataset contains 10,000 synthetic industrial observations and 14 original variables.

## Original Variables

| Variable | Data type | Unit | Description | Model use |
|---|---|---|---|---|
| UDI | Integer | None | Unique record identifier | Excluded |
| Product ID | String | None | Product identifier | Excluded |
| Type | Category | None | Product quality category | Included |
| Air temperature [K] | Float | Kelvin | Ambient temperature | Included |
| Process temperature [K] | Float | Kelvin | Process operating temperature | Included |
| Rotational speed [rpm] | Integer | RPM | Machine rotational speed | Included |
| Torque [Nm] | Float | Nm | Rotational force | Included |
| Tool wear [min] | Integer | Minutes | Tool usage duration | Included |
| Machine failure | Binary | None | Machine failure classification label | Target |
| TWF | Binary | None | Tool wear failure | Excluded |
| HDF | Binary | None | Heat dissipation failure | Excluded |
| PWF | Binary | None | Power failure | Excluded |
| OSF | Binary | None | Overstrain failure | Excluded |
| RNF | Binary | None | Random failure | Excluded |

## Engineered Features

| Feature | Formula | Unit |
|---|---|---|
| Temperature_difference | Process temperature minus air temperature | Kelvin |
| Mechanical_power_W | Torque × rotational speed × 2π / 60 | Watts |
| Wear_torque_interaction | Tool wear × torque | Nm·min |

## Product Category Encoding

- L (Low): 0
- M (Medium): 1
- H (High): 2

## Target Encoding

- 0: Normal operating condition
- 1: Machine failure condition

## Data Quality

- Total observations: 10,000
- Missing values: 0
- Duplicate rows: 0
- Normal observations: 96.61%
- Failure observations: 3.39%

## Preprocessing

Records are ordered by UDI. Identifiers and failure-mechanism indicators are removed to prevent their use as predictors. Square brackets are removed from feature names for XGBoost compatibility.

The dataset is divided into 8,000 development records and 2,000 holdout test records.

## Limitations

The dataset is synthetic and contains imbalanced classes. Record ordering does not establish a verified calendar-based forecasting task. Actual maintenance costs and industrial operating outcomes are unavailable.

## Source

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
