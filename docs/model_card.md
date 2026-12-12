# SmartMaint AI – Model Card

## Model Details

- Model name: SmartMaint AI Random Forest
- Version: 1.0
- Module: M516 – Business Project in Big Data & AI
- Task: Binary machine failure classification
- Algorithm: Random Forest Classifier
- Number of trees: 200
- Maximum tree depth: 10
- Class weighting: Balanced
- Random seed: 42
- Optimised classification threshold: 0.02
- Default classification threshold: 0.50

## Intended Use

The model supports academic exploration of industrial maintenance decisions by classifying machine operating conditions.

The intended users are maintenance managers, production managers and industrial data analysts.

The model is not approved for autonomous industrial operation or safety-critical decisions.

## Training Data

The AI4I 2020 Predictive Maintenance Dataset contains 10,000 synthetic observations.

The model uses nine input features, including three engineered features. Identifiers and failure-mechanism indicators are excluded.

The ordered development dataset contains 8,000 observations. The holdout test dataset contains 2,000 observations.

## Validation Strategy

Four-fold expanding-window validation was used for model selection.

Random Forest achieved a mean validation F1-score of 0.6693 and a mean validation ROC-AUC of 0.9313.

Threshold optimisation was performed using out-of-fold development predictions and a hypothetical maintenance cost function.

## Holdout Performance

| Metric | Value |
|---|---:|
| Accuracy | 0.881500 |
| Precision | 0.138686 |
| Recall | 0.974359 |
| F1-score | 0.242812 |
| ROC-AUC | 0.982570 |
| Average Precision | 0.794536 |

## Confusion Matrix

- True negatives: 1,725
- False positives: 236
- False negatives: 1
- True positives: 38

## Product Category Evaluation

| Category | Test records | Actual failures | Recall |
|---|---:|---:|---:|
| Low | 1,184 | 32 | 96.88% |
| Medium | 595 | 7 | 100% |
| High | 221 | 0 | Undefined |

Failure detection performance cannot be established for the high-quality category because no failures occurred in that test segment.

## Model Explainability

Permutation importance identified wear–torque interaction and mechanical power as the two most influential features in the holdout evaluation.

Feature importance does not establish causality and may be affected by correlated variables.

## Reliability and Robustness

- Automated dataset and feature tests: 10/10 passed
- Input robustness tests: 5/5 passed in the development notebook
- Mean prediction latency: 60.92 ms
- 95th percentile latency: 73.14 ms
- Maximum latency: 102.15 ms
- Reproducibility verification: Passed

## Distribution Shift Monitoring

The proposed monitoring threshold is a Kolmogorov–Smirnov statistic of 0.10.

The following features exceeded this threshold:

- Temperature difference: 0.6954
- Air temperature: 0.5829
- Process temperature: 0.3221

These results demonstrate distribution differences between ordered dataset partitions, not live industrial drift.

## Known Risks and Limitations

The model exhibits potential overfitting, with an average training-validation ROC-AUC gap of 0.0687.

The high-recall threshold results in low precision and additional inspection workload.

The default model achieved a lower simulated holdout cost than the threshold-optimised model.

Risk scores are not calibrated probabilities of actual industrial failure.

## Business Impact

The threshold-optimised model achieved a simulated cost reduction of 62.31% relative to a no-detection baseline.

This estimate assumes hypothetical failure costs, inspection costs and full intervention effectiveness.

Real-world financial benefits require a controlled industrial pilot.

## Monitoring and Maintenance Plan

Future deployment should monitor sensor distributions, false alarm rates, missed failures, prediction latency and inspection outcomes.

A distribution shift alert should trigger investigation and model reassessment rather than automatic retraining.

Any updated model should be validated and versioned before deployment.
