
import pandas as pd
import numpy as np


def engineer_features(data):

    print("\nStarting feature engineering...")

    df = data.copy()

    # Standardize column names
    df.columns = df.columns.str.lower()

    # 1. Total bytes transferred
    if "sbytes" in df.columns and "dbytes" in df.columns:
        df["total_bytes"] = df["sbytes"] + df["dbytes"]

    # 2. Total packets transferred
    if "spkts" in df.columns and "dpkts" in df.columns:
        df["total_packets"] = df["spkts"] + df["dpkts"]

    # 3. Total network load
    if "sload" in df.columns and "dload" in df.columns:
        df["total_load"] = df["sload"] + df["dload"]

    # 4. Source and destination rates
    if "dur" in df.columns:

        duration = pd.to_numeric(
            df["dur"], errors="coerce"
        )

        # Avoid division by zero and extremely small durations
        duration = duration.clip(lower=0.001)

        if "sbytes" in df.columns:
            df["source_byte_rate"] = df["sbytes"] / duration

        if "dbytes" in df.columns:
            df["destination_byte_rate"] = df["dbytes"] / duration

        if "spkts" in df.columns:
            df["source_packet_rate"] = df["spkts"] / duration

        if "dpkts" in df.columns:
            df["destination_packet_rate"] = df["dpkts"] / duration

    # 5. Time-based features
    if "stime" in df.columns:

        df["network_time"] = pd.to_numeric(
            df["stime"], errors="coerce"
        )

        df["time_window"] = df["network_time"] // 60

        # Requests per source IP per 60-second window
        if "srcip" in df.columns:

            df["requests_per_minute"] = (
                df.groupby(
                    ["srcip", "time_window"]
                )["srcip"].transform("count")
            )

        # Time-based variation
        df["time_difference"] = (
            df["network_time"] - df["network_time"].min()
        )

    # 6. Remove unnecessary columns
    columns_to_remove = [
        "id",
        "srcip",
        "dstip",
        "sport",
        "dsport",
        "proto",
        "service",
        "state",
        "attack_cat",
        "label",
        "network_time",
        "stime",
        "ltime"
    ]

    df.drop(
        columns=columns_to_remove,
        errors="ignore",
        inplace=True
    )

    # 7. Keep numerical features only
    df = df.select_dtypes(include=[np.number])

    # 8. Handle infinite and missing values
    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    for column in df.columns:

        median_value = df[column].median()

        if pd.isna(median_value):
            median_value = 0

        df[column] = df[column].fillna(median_value)

    # 9. Feature diagnostics
    print("\nFeature Diagnostics:")

    print("Total records:", len(df))
    print("Total features:", df.shape[1])
    print("Duplicate rows:", df.duplicated().sum())

    print(
        "Infinite values:",
        np.isinf(df.to_numpy()).sum()
    )

    print(
        "Missing values:",
        df.isnull().sum().sum()
    )

    print("\nLargest feature values:")

    print(
        df.max()
        .sort_values(ascending=False)
        .head(10)
    )

    print("\nFeature engineering completed!")

    return df
