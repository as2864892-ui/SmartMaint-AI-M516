import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
from pathlib import Path

st.set_page_config(
    page_title="SmartMaint AI",
    page_icon="⚙️",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    return joblib.load(
BASE / "smartmaint_model.pkl"
    )

@st.cache_data
def load_report(filename):
    return pd.read_csv(
BASE / filename
    )

artifact = load_model()

model = artifact["model"]
features = artifact["features"]
threshold = artifact["threshold"]

st.sidebar.title("SmartMaint AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Machine Analysis",
        "Model Performance",
        "Business Cost Simulator",
        "Model Monitoring"
    ]
)

st.sidebar.divider()
st.sidebar.write("Module: M516")
st.sidebar.write("Model:", artifact["model_name"])
st.sidebar.caption("Business Project in Big Data & AI")

st.title("⚙️ SmartMaint AI")
st.caption(
    "Industrial Machine Failure Classification "
    "and Maintenance Decision Support"
)

st.info(
    "Academic prototype using synthetic industrial "
    "data. Not intended for safety-critical decisions."
)

if page == "Machine Analysis":

    st.header("Machine Operating Conditions")

    mode = st.selectbox(
        "Maintenance Strategy",
        [
            "High Recall - Optimised Threshold",
            "Default Random Forest"
        ]
    )

    active_threshold = (
        threshold if mode.startswith("High Recall")
        else 0.5
    )

    col1, col2 = st.columns(2)

    with col1:

        quality = st.selectbox(
            "Product Quality",
            ["L", "M", "H"],
            index=1
        )

        air = st.number_input(
            "Air Temperature (K)",
            290.0, 310.0, 298.0
        )

        process = st.number_input(
            "Process Temperature (K)",
            300.0, 325.0, 309.0
        )

    with col2:

        rpm = st.number_input(
            "Rotational Speed (RPM)",
            1100, 3000, 1500
        )

        torque = st.number_input(
            "Torque (Nm)",
            0.0, 100.0, 40.0
        )

        wear = st.number_input(
            "Tool Wear (Minutes)",
            0, 300, 120
        )

    if st.button(
        "Analyse Machine Conditions",
        type="primary"
    ):

        if process < air:
            st.error(
                "Process temperature must not "
                "be below air temperature."
            )
            st.stop()

        input_data = pd.DataFrame([{
            "Type": {"L": 0, "M": 1, "H": 2}[quality],
            "Air temperature K": air,
            "Process temperature K": process,
            "Rotational speed rpm": rpm,
            "Torque Nm": torque,
            "Tool wear min": wear,
            "Temperature_difference": process - air,
            "Mechanical_power_W":
                torque * rpm * 2 * np.pi / 60,
            "Wear_torque_interaction": wear * torque
        }])

        input_data = input_data[features]

        if not np.isfinite(
            input_data.to_numpy(dtype=float)
        ).all():
            st.error("Invalid input values")
            st.stop()

        start = time.perf_counter()

        risk = float(
            model.predict_proba(input_data)[0][1]
        )

        prediction = int(
            risk >= active_threshold
        )

        latency = (
            time.perf_counter() - start
        ) * 1000

        st.divider()

        a, b, c, d = st.columns(4)

        a.metric("Model Risk Score", f"{risk:.2%}")

        b.metric(
            "Machine Status",
            "Inspect" if prediction else "Normal"
        )

        c.metric(
            "Prediction Latency",
            f"{latency:.2f} ms"
        )

        d.metric(
            "Decision Threshold",
            f"{active_threshold:.2f}"
        )

        st.progress(risk)

        if prediction == 1:

            st.warning(
                "Inspection recommended. "
                "The model has classified the "
                "operating conditions as abnormal."
            )

            st.write(
                "Review machine load, tool wear "
                "and temperature conditions with "
                "qualified maintenance personnel."
            )

        else:

            st.success(
                "No failure classified. Continue "
                "routine monitoring and maintenance."
            )

        st.subheader("Engineered Machine Features")

        a, b, c = st.columns(3)

        a.metric(
            "Temperature Difference",
            f"{process-air:.2f} K"
        )

        b.metric(
            "Mechanical Power",
            f"{torque*rpm*2*np.pi/60:,.2f} W"
        )

        c.metric(
            "Wear-Torque Interaction",
            f"{wear*torque:,.2f}"
        )

        st.dataframe(
            input_data,
            use_container_width=True
        )

        st.caption(
            "Risk scores are model outputs and "
            "have not been calibrated as real-world "
            "failure probabilities."
        )

elif page == "Model Performance":

    st.header("Machine Learning Evaluation")

    metrics = load_report("final_metrics.csv")

    scores = metrics.set_index(
        "Metric"
    )["Score"]

    a, b, c, d = st.columns(4)

    a.metric(
        "Accuracy",
        f"{scores['Accuracy']:.2%}"
    )

    b.metric(
        "Recall",
        f"{scores['Recall']:.2%}"
    )

    c.metric(
        "ROC-AUC",
        f"{scores['ROC-AUC']:.2%}"
    )

    d.metric(
        "Precision",
        f"{scores['Precision']:.2%}"
    )

    st.subheader("Model Validation Comparison")

    comparison = load_report(
        "model_comparison.csv"
    )
st.dataframe(
    drift,
    use_container_width=True,
    column_config={
        "KS_Statistic": st.column_config.NumberColumn(
            "KS Statistic",
            format="%.4f"
        ),
        "P_Value": st.column_config.NumberColumn(
            "P-Value",
            format="%.2e"
        )
    }
)
    
    )

   st.bar_chart(
    comparison.set_index("Model")[
        ["Precision", "Recall", "F1", "ROC_AUC"]
    ],
    stack=False
       ]
    )

    st.subheader("Maintenance Strategy Benchmark")

    st.dataframe(
        load_report("benchmark_comparison.csv"),
        use_container_width=True
    )

    st.subheader("Feature Importance")

    importance = load_report(
        "permutation_importance.csv"
    )

    st.bar_chart(
        importance.set_index("Feature")[
            "Importance"
        ],
        horizontal=True
    )

    st.subheader("Product Category Performance")

    st.dataframe(
        load_report("segment_analysis.csv"),
        use_container_width=True
    )

    st.caption(
        "Undefined recall is shown as missing "
        "where no actual failures occurred."
    )

elif page == "Business Cost Simulator":

    st.header("Maintenance Cost Optimisation")

    st.subheader("Observed Test Scenario")

    costs = load_report("business_costs.csv")

    st.dataframe(
        costs,
        use_container_width=True
    )

    st.bar_chart(
        costs.set_index("Strategy")[
            "Estimated Cost"
        ]
    )

    baseline = float(
        costs.iloc[0]["Estimated Cost"]
    )

    optimised = float(
        costs.iloc[2]["Estimated Cost"]
    )

    a, b = st.columns(2)

    a.metric(
        "Simulated Savings",
        f"€{baseline-optimised:,.0f}"
    )

    b.metric(
        "Simulated Cost Reduction",
        f"{(baseline-optimised)/baseline:.2%}"
    )

    st.divider()

    st.subheader("Interactive Cost Scenario")

    failure_cost = st.number_input(
        "Cost per Missed Failure (EUR)",
        min_value=0,
        value=5000,
        step=500
    )

    inspection_cost = st.number_input(
        "Cost per Inspection (EUR)",
        min_value=0,
        value=250,
        step=50
    )

    effectiveness = st.slider(
        "Assumed Intervention Effectiveness (%)",
        0, 100, 100
    ) / 100

    predictions = load_report(
        "test_predictions.csv"
    )

    actual = predictions["Actual"]
    predicted = predictions["Predicted"]

    tp = int(
        ((actual == 1) & (predicted == 1)).sum()
    )

    fp = int(
        ((actual == 0) & (predicted == 1)).sum()
    )

    fn = int(
        ((actual == 1) & (predicted == 0)).sum()
    )

    simulated_baseline = (
        tp + fn
    ) * failure_cost

    simulated_ai_cost = (
        (fn + tp * (1-effectiveness))
        * failure_cost
        + (fp + tp) * inspection_cost
    )

    simulated_savings = (
        simulated_baseline - simulated_ai_cost
    )

    a, b, c = st.columns(3)

    a.metric(
        "Baseline Cost",
        f"€{simulated_baseline:,.0f}"
    )

    b.metric(
        "AI-Supported Cost",
        f"€{simulated_ai_cost:,.0f}"
    )

    c.metric(
        "Net Savings",
        f"€{simulated_savings:,.0f}"
    )

    scenario = pd.DataFrame({
        "Strategy": [
            "No Detection",
            "AI-Supported Maintenance"
        ],
        "Cost": [
            simulated_baseline,
            simulated_ai_cost
        ]
    })

    st.bar_chart(
        scenario.set_index("Strategy")
    )

    st.caption(
        "Hypothetical financial simulation. "
        "Actual intervention effectiveness and "
        "industrial maintenance costs are unknown."
    )

elif page == "Model Monitoring":

    st.header("Model Reliability and Monitoring")

    st.subheader("Data Distribution Drift")

    drift = load_report("data_drift.csv")

    detected = int(
        (drift["Drift"] == "Detected").sum()
    )

    st.metric("Features Flagged", detected)

    st.dataframe(
        drift,
        use_container_width=True
    )

    st.bar_chart(
        drift.set_index("Feature")[
            "KS_Statistic"
        ],
        horizontal=True
    )

    st.caption(
        "Proposed KS monitoring threshold: 0.10. "
        "This compares ordered dataset partitions, "
        "not live industrial sensor streams."
    )

    st.subheader("Overfitting Evaluation")

    overfit = load_report(
        "overfitting_analysis.csv"
    )

    st.line_chart(
        overfit.set_index("Fold")[
            ["Training_AUC", "Validation_AUC"]
        ]
    )

    st.subheader("Input Robustness Tests")

    robustness = load_report(
        "robustness_tests.csv"
    )

    st.dataframe(
        robustness,
        use_container_width=True
    )

    st.metric(
        "Tests Passed",
        f"{(robustness['Result']=='PASS').sum()}"
        f"/{len(robustness)}"
    )

    st.subheader("Prediction Latency")

    latency = load_report(
        "latency_results.csv"
    )["Prediction_Latency_ms"]

    a, b, c = st.columns(3)

    a.metric(
        "Mean Latency",
        f"{latency.mean():.2f} ms"
    )

    b.metric(
        "95th Percentile",
        f"{latency.quantile(0.95):.2f} ms"
    )

    c.metric(
        "Maximum Latency",
        f"{latency.max():.2f} ms"
    )

    st.line_chart(latency)

st.divider()

st.caption(
    "SmartMaint AI | M516 Business Project in Big Data & AI"
)
