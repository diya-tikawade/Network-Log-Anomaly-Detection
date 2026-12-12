
import pandas as pd
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "network_logs.csv"


def load_network_data(sample_size=10000):

    print("\nLoading network dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    # Load dataset
    data = pd.read_csv(DATASET_PATH)

    print("Original dataset shape:", data.shape)

    # Select a manageable random sample
    if len(data) > sample_size:
        data = data.sample(
            n=sample_size,
            random_state=42
        )

    # Remove duplicate records
    original_count = len(data)
    data = data.drop_duplicates()

    duplicates_removed = original_count - len(data)

    print("Duplicate records removed:", duplicates_removed)

    # Replace infinite values with missing values
    data = data.replace(
        [float("inf"), float("-inf")],
        pd.NA
    )

    # Handle missing numerical values
    numeric_columns = data.select_dtypes(
        include=["number"]
    ).columns

    for column in numeric_columns:

        median_value = data[column].median()

        if pd.isna(median_value):
            median_value = 0

        data[column] = data[column].fillna(median_value)

    # Handle missing categorical values
    categorical_columns = data.select_dtypes(
        include=["object"]
    ).columns

    data[categorical_columns] = data[
        categorical_columns
    ].fillna("unknown")

    # Final data validation
    print("\nPreprocessing Diagnostics:")
    print("Processed dataset shape:", data.shape)
    print("Missing values:", data.isnull().sum().sum())
    print("Infinite values:", data.select_dtypes(
        include=["number"]
    ).isin([float("inf"), float("-inf")]).sum().sum())

    print("\nData preprocessing completed!")

    return data
