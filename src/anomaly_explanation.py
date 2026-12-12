
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"


def explain_anomalies(results, top_n=100):

    print("\nGenerating anomaly explanations...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = results.copy()

    # Calculate anomaly rankings
    df["Isolation_Rank"] = df["Isolation_Score"].rank(pct=True)
    df["LOF_Rank"] = df["LOF_Score"].rank(pct=True)

    # Calculate combined anomaly score
    df["Combined_Score"] = (
        df["Isolation_Rank"] + df["LOF_Rank"]
    ) / 2

    # Select anomalous records
    anomalies = df[
        df["Anomaly_Count"] > 0
    ].copy()

    anomalies = anomalies.sort_values(
        by="Combined_Score",
        ascending=False
    )

    # Select numerical feature columns
    excluded_columns = [
        "Isolation_Forest",
        "Isolation_Score",
        "LOF",
        "LOF_Score",
        "Isolation_Forest_Status",
        "LOF_Status",
        "Anomaly_Count",
        "Final_Status",
        "Isolation_Rank",
        "LOF_Rank",
        "Combined_Score"
    ]

    feature_columns = [
        col for col in df.columns
        if col not in excluded_columns
    ]

    # Convert features to numeric
    numeric_features = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    numeric_features = numeric_features.fillna(0)

    # Calculate median and standard deviation
    median_values = numeric_features.median()

    std_values = numeric_features.std().replace(0, 1)

    # Generate anomaly explanations
    explanations = []

    for index, row in anomalies.iterrows():

        deviations = (
            (numeric_features.loc[index] - median_values)
            / std_values
        ).abs()

        deviations = deviations.dropna()

        top_features = deviations.nlargest(3)

        explanation_parts = []

        for feature, value in top_features.items():

            actual_value = numeric_features.loc[index, feature]
            median_value = median_values[feature]

            direction = (
                "higher"
                if actual_value > median_value
                else "lower"
            )

            explanation_parts.append(
                f"{feature} ({direction} than normal, "
                f"deviation: {value:.2f})"
            )

        explanation = ", ".join(explanation_parts)

        explanations.append(explanation)

    anomalies["Explanation"] = explanations

    # Select top anomalies
    top_anomalies = anomalies.head(top_n).copy()

    # Add anomaly ranking
    top_anomalies.insert(
        0,
        "Anomaly_Rank",
        range(1, len(top_anomalies) + 1)
    )

    # Save CSV
    output_path = OUTPUT_DIR / "top_anomalies.csv"

    top_anomalies.to_csv(
        output_path,
        index=False
    )

    print("Anomaly explanations generated!")
    print("Total detected anomalies:", len(anomalies))
    print("Top records saved:", output_path)

    return top_anomalies
