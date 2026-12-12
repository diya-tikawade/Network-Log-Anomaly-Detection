
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


def detect_anomalies(features):

    print("\nStarting anomaly detection...")

    # Scale numerical features
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    # Isolation Forest
    print("Running Isolation Forest...")

    isolation_model = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42
    )

    isolation_predictions = isolation_model.fit_predict(
        scaled_features
    )

    isolation_scores = -isolation_model.decision_function(
        scaled_features
    )

    # Local Outlier Factor
    print("\nRunning Local Outlier Factor...")

    lof_model = LocalOutlierFactor(
        n_neighbors=35,
        contamination=0.05,
        novelty=False
    )

    lof_predictions = lof_model.fit_predict(
        scaled_features
    )

    lof_scores = -lof_model.negative_outlier_factor_

    # Validate LOF scores
    if not pd.Series(lof_scores).replace(
        [float("inf"), float("-inf")], pd.NA
    ).notna().all():
        raise ValueError("Invalid LOF scores detected!")

    # Store results
    results = features.copy()

    results["Isolation_Forest"] = isolation_predictions
    results["Isolation_Score"] = isolation_scores

    results["LOF"] = lof_predictions
    results["LOF_Score"] = lof_scores

    # Convert predictions
    results["Isolation_Forest_Status"] = results[
        "Isolation_Forest"
    ].map({
        -1: "Anomaly",
        1: "Normal"
    })

    results["LOF_Status"] = results[
        "LOF"
    ].map({
        -1: "Anomaly",
        1: "Normal"
    })

    # Combined anomaly detection
    results["Anomaly_Count"] = (
        (results["Isolation_Forest"] == -1).astype(int)
        +
        (results["LOF"] == -1).astype(int)
    )

    results["Final_Status"] = results[
        "Anomaly_Count"
    ].map({
        0: "Normal",
        1: "Potential Anomaly",
        2: "Anomaly"
    })

    # LOF diagnostics
    print("\nLOF Score Diagnostics:")
    print("Minimum:", results["LOF_Score"].min())
    print("Maximum:", results["LOF_Score"].max())
    print("Mean:", results["LOF_Score"].mean())
    print("Median:", results["LOF_Score"].median())

    print(
        "Records with LOF score above 10:",
        (results["LOF_Score"] > 10).sum()
    )

    print(
        "Records with LOF score above 100:",
        (results["LOF_Score"] > 100).sum()
    )

    print("\nAnomaly detection completed!")

    print("\nIsolation Forest Results:")
    print(results["Isolation_Forest_Status"].value_counts())

    print("\nLocal Outlier Factor Results:")
    print(results["LOF_Status"].value_counts())

    return results
