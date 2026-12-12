import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


# Output directory
BASE_DIR = Path(__file__).resolve().parent.parent
PLOT_DIR = BASE_DIR / "outputs" / "plots"


def generate_visualizations(results):

    print("\nGenerating visualizations...")

    # Create output directory
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # Select original numerical features
    excluded_columns = [
        "Isolation_Forest",
        "Isolation_Score",
        "LOF",
        "LOF_Score",
        "Isolation_Forest_Status",
        "LOF_Status",
        "Anomaly_Count",
        "Final_Status"
    ]

    features = results.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    # Scale features
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    # Apply PCA
    print("Applying PCA...")

    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(scaled_features)

    print(
        "PCA explained variance:",
        round(sum(pca.explained_variance_ratio_) * 100, 2),
        "%"
    )

    # Plot 1: Isolation Forest
    plt.figure(figsize=(9, 6))

    normal = results["Isolation_Forest"] == 1
    anomaly = results["Isolation_Forest"] == -1

    plt.scatter(
        reduced_data[normal, 0],
        reduced_data[normal, 1],
        label="Normal",
        alpha=0.5,
        s=15
    )

    plt.scatter(
        reduced_data[anomaly, 0],
        reduced_data[anomaly, 1],
        label="Anomaly",
        alpha=0.8,
        s=20
    )

    plt.title("Isolation Forest Anomaly Detection")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "isolation_forest.png")
    plt.close()

    # Plot 2: Local Outlier Factor
    plt.figure(figsize=(9, 6))

    normal = results["LOF"] == 1
    anomaly = results["LOF"] == -1

    plt.scatter(
        reduced_data[normal, 0],
        reduced_data[normal, 1],
        label="Normal",
        alpha=0.5,
        s=15
    )

    plt.scatter(
        reduced_data[anomaly, 0],
        reduced_data[anomaly, 1],
        label="Anomaly",
        alpha=0.8,
        s=20
    )

    plt.title("Local Outlier Factor Anomaly Detection")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "lof.png")
    plt.close()

    # Plot 3: Combined PCA Visualization
    plt.figure(figsize=(9, 6))

    normal = results["Final_Status"] == "Normal"
    potential = results["Final_Status"] == "Potential Anomaly"
    anomaly = results["Final_Status"] == "Anomaly"

    plt.scatter(
        reduced_data[normal, 0],
        reduced_data[normal, 1],
        label="Normal",
        alpha=0.5,
        s=15
    )

    plt.scatter(
        reduced_data[potential, 0],
        reduced_data[potential, 1],
        label="Potential Anomaly",
        alpha=0.7,
        s=20
    )

    plt.scatter(
        reduced_data[anomaly, 0],
        reduced_data[anomaly, 1],
        label="Anomaly",
        alpha=0.8,
        s=20
    )

    plt.title("PCA - Network Anomaly Visualization")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "pca_visualization.png")
    plt.close()

    # Plot 4: t-SNE Visualization
    print("Applying t-SNE...")

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        random_state=42,
        init="pca",
        learning_rate="auto"
    )

    tsne_data = tsne.fit_transform(scaled_features)

    plt.figure(figsize=(9, 6))

    plt.scatter(
        tsne_data[normal, 0],
        tsne_data[normal, 1],
        label="Normal",
        alpha=0.5,
        s=15
    )

    plt.scatter(
        tsne_data[potential, 0],
        tsne_data[potential, 1],
        label="Potential Anomaly",
        alpha=0.7,
        s=20
    )

    plt.scatter(
        tsne_data[anomaly, 0],
        tsne_data[anomaly, 1],
        label="Anomaly",
        alpha=0.8,
        s=20
    )

    plt.title("t-SNE - Network Anomaly Visualization")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "tsne_visualization.png")
    plt.close()

    print("\nAll visualizations saved successfully!")