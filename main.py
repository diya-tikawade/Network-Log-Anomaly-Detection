
from pathlib import Path

from src.data_preprocessing import load_network_data
from src.feature_engineering import engineer_features
from src.anomaly_detection import detect_anomalies
from src.visualization import generate_visualizations
from src.anomaly_explanation import explain_anomalies


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"


def main():

    print("=" * 55)
    print(" NETWORK LOG ANOMALY DETECTION SYSTEM")
    print("=" * 55)

    # Step 1: Load and preprocess dataset
    data = load_network_data(sample_size=10000)

    # Step 2: Feature engineering
    features = engineer_features(data)

    # Step 3: Detect anomalies
    results = detect_anomalies(features)

    # Step 4: Generate visualizations
    generate_visualizations(results)

    # Step 5: Generate anomaly explanations
    top_anomalies = explain_anomalies(results, top_n=100)

    # Step 6: Save complete results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        OUTPUT_DIR / "anomaly_results.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print(" PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 55)

    print("\nTotal records processed:", len(data))
    print("Total features generated:", features.shape[1])
    print("Total anomalies detected:", (results["Anomaly_Count"] > 0).sum())
    print("Top anomalies saved:", len(top_anomalies))

    print("\nResults saved in the outputs folder.")
    print("Visualizations saved in outputs/plots.")


if __name__ == "__main__":
    main()
