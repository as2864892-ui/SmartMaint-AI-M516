
# SmartMaint AI

## AI-Driven Industrial Machine Failure Classification and Maintenance Cost Optimisation

**Module:** M516 – Business Project in Big Data & AI

**Live Application:** https://smartmaint-ai-m516.streamlit.app/

## Project Overview

SmartMaint AI is a decision support software that applies machine learning techniques to detect failure conditions in industrial machines and assess the maintenance policies. SmartMaint AI incorporates information from sensors, engineering features, prediction and classification, and finance simulation.

## Business Objectives

- Detect abnormal machine operational status.
- Decrease machine failure misses.
- Compare machine learning versus rules-based maintenance approaches.
- Estimate potential maintenance cost savings.
- Offer an interactive and reproducible decision support tool.

## Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

- Records: 10,000
- Original variables: 14
- Model input features: 9
- Normal observations: 9,661
- Failure observations: 339
- Missing values: 0

Dataset source:

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The dataset is synthetic and does not contain verified real-world maintenance costs or calendar timestamps.

## Methodology

The project implements data validation, exploratory analysis, feature engineering, ordered expanding-window validation, machine learning classification, threshold optimisation and business evaluation.

The evaluated algorithms include:

- Dummy Classifier
- Logistic Regression
- Random Forest
- XGBoost

Random Forest was selected based on its superior mean validation F1-score.

Three engineering-based features were created: temperature difference, mechanical power and wear–torque interaction.

## Final Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 88.15% |
| Precision | 13.87% |
| Recall | 97.44% |
| F1-score | 24.28% |
| ROC-AUC | 98.26% |
| Average Precision | 79.45% |
| Decision threshold | 0.02 |

The threshold-optimised Random Forest classified 38 out of 39 failures in the 2,000-record holdout dataset, with one failure misclassified and 236 false alarms.

## Business Evaluation

| Maintenance strategy | Simulated cost |
|---|---:|
| No failure detection | €195,000 |
| Rule-based maintenance | €77,500 |
| Default Random Forest | €66,750 |
| Threshold-optimised Random Forest | €73,500 |

The threshold-optimised model achieved simulated savings of €121,500 compared with no detection, representing a cost reduction of 62.31%.

The financial simulation assumes €5,000 per missed failure, €250 per inspection and full intervention effectiveness. These are hypothetical assumptions rather than observed industrial savings.

The default Random Forest achieved a lower test cost, while the threshold-optimised model achieved higher failure recall.

## System Architecture

Dataset → Data Validation → Feature Engineering → Model Training → Threshold Optimisation → Evaluation → Streamlit Application

## Application Features

- Interactive Classification of Machine Condition
- Default & High Recall Maintenance Approaches
- Performance Dashboard for Models
- Feature Importance Study
- Cost Simulator for Business
- Performance Analysis of Product Categories
- Distribution Shift Monitoring
- Robustness & Latency Results

## Repository Structure

| File or directory | Purpose |
|---|---|
| app.py | Streamlit application |
| SmartMaint_AI_M516.ipynb | Full model development and evaluation |
| SmartMaint_AI_Reproducibility_Test.ipynb | Reproducibility verification |
| ai4i2020.csv | Original dataset |
| processed_data.csv | Processed dataset |
| smartmaint_model.pkl | Saved Random Forest model |
| src/ | Reusable Python modules and configuration |
| tests/ | Automated feature and dataset tests |
| docs/ | Technical documentation |
| requirements.txt | Application dependencies |
| reproducibility_verification.csv | Reproduced metric comparison |
| Evaluation CSV files | Recorded experimental results |

## Installation and Execution

The verified development environment uses Python 3.13.

Clone the repository:

`git clone https://github.com/as2864892-ui/SmartMaint-AI-M516.git`

Enter the project directory:

`cd SmartMaint-AI-M516`

Install dependencies:

`python -m pip install -r requirements.txt`

Install additional testing and configuration dependencies:

`python -m pip install pytest pyyaml`

Run automated tests:

`python -m pytest tests/ -v`

Reproduce the selected Random Forest model:

`python -m src.train`

Evaluate the reproduced model:

`python -m src.evaluate`

Launch the application:

`python -m streamlit run app.py`

The copied model and evaluation scores are stored in a new reproduced directory without replacing the deployed model.

The full four-model comparison and MLflow experiment logging can be found in the primary notebook. The other notebook dependencies include XGBoost and MLflow.

## Reproducibility

All ten automated test cases succeeded. All six reported evaluation metrics were independently confirmed in the new run of the Random Forest pipeline.

## Limitations

- The use of synthetic data leads to limited generalisability in industry.
- The model provides condition categorisations and not verified failure predictions.
- There is a strong imbalance in the data set.
- The optimal threshold creates numerous false positives.
- Three numerical variables had distribution changes.
- Model risk scores are not calibrated to real-life failure probabilities.
- Cost savings are calculated.
- Industrial testing is needed for implementation.

## Intended Use

This project is an academic prototype for maintenance decision support. It is not intended for autonomous machine shutdown or safety-critical industrial decisions.

## References

Matzka, S. (2020) AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. Available at: https://doi.org/10.24432/C5HS5C.
