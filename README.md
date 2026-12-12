
# SmartMaint AI

## AI-Driven Industrial Machine Failure Classification and Maintenance Cost Optimisation

**Module:** M516 – Business Project in Big Data & AI

**Live Application:** https://smartmaint-ai-m516.streamlit.app/

## Project Overview

SmartMaint AI is a machine learning-based decision-support application designed to identify industrial machine failure conditions and evaluate maintenance strategies. The system combines operational sensor data, engineering-based feature extraction, predictive classification and simulated financial analysis.

## Business Objectives

- Identify abnormal machine operating conditions.
- Reduce missed machine failures.
- Compare machine learning and rule-based maintenance strategies.
- Evaluate hypothetical maintenance cost reductions.
- Provide an interactive and reproducible decision-support application.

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

The threshold-optimised Random Forest detected 38 of 39 failures in the 2,000-record holdout dataset, with one missed failure and 236 false alarms.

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

- Interactive machine condition classification
- Default and high-recall maintenance strategies
- Model performance dashboard
- Feature importance analysis
- Business cost simulator
- Product category performance analysis
- Distribution shift monitoring
- Robustness and latency results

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

The reproduced model and evaluation results are saved in a separate reproduced directory without overwriting the deployed model.

The complete four-model comparison and MLflow experiment tracking are available in the main notebook. Additional notebook dependencies include XGBoost and MLflow.

## Reproducibility

All ten automated tests passed. The independently rerun Random Forest pipeline reproduced all six reported evaluation metrics within the specified numerical tolerance.

## Limitations

- Synthetic data limits industrial generalisability.
- The model produces condition classifications rather than verified future failure forecasts.
- The dataset is highly imbalanced.
- The optimised threshold generates substantial false alarms.
- Three numerical features demonstrated distribution shifts.
- Model risk scores are not calibrated real-world failure probabilities.
- Financial savings are simulated.
- Live industrial validation is required before operational adoption.

## Intended Use

This project is an academic prototype for maintenance decision support. It is not intended for autonomous machine shutdown or safety-critical industrial decisions.

## References

Matzka, S. (2020) AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. Available at: https://doi.org/10.24432/C5HS5C.
