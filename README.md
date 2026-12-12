# Network Log Anomaly Detection System

## 1. Project Overview

The **Network Log Anomaly Detection System** is a machine learning-based project designed to identify unusual patterns and potentially suspicious activities in network traffic data.

The system uses two unsupervised machine learning algorithms, **Isolation Forest** and **Local Outlier Factor (LOF)**, to detect network anomalies. It combines the predictions of both algorithms to classify network records into three categories:

- Normal
- Potential Anomaly
- Anomaly

The project also uses Principal Component Analysis (PCA) and t-Distributed Stochastic Neighbor Embedding (t-SNE) to visualize network traffic patterns. Additionally, it generates explanations for detected anomalies and exports the results into CSV files.

## 2. Project Objectives

- Load and preprocess network traffic data.
- Perform feature engineering to extract useful network features.
- Detect anomalies using Isolation Forest.
- Identify local outliers using Local Outlier Factor.
- Combine predictions from both algorithms.
- Visualize network traffic patterns using PCA and t-SNE.
- Generate explanations for detected anomalies.
- Export anomaly detection results into CSV files.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and feature scaling |
| Matplotlib | Data visualization |
| PCA | Dimensionality reduction |
| t-SNE | High-dimensional data visualization |
| Visual Studio Code | Development environment |

## 4. Machine Learning Algorithms

### 4.1 Isolation Forest

Isolation Forest is an unsupervised machine learning algorithm used to identify anomalies by isolating unusual data points through random decision trees.

It identifies records that are different from the majority of network traffic records.

### 4.2 Local Outlier Factor (LOF)

Local Outlier Factor identifies anomalies by comparing the local density of a data point with the density of its neighboring points.

Records with significantly different local densities are considered potential outliers.

### 4.3 Combined Anomaly Detection

The system combines predictions from Isolation Forest and Local Outlier Factor.

| Isolation Forest | LOF | Final Classification |
|---|---|---|
| Normal | Normal | Normal |
| Anomaly | Normal | Potential Anomaly |
| Normal | Anomaly | Potential Anomaly |
| Anomaly | Anomaly | Anomaly |

## 5. Project Structure

```text
Network_Anomaly_Detection/
│
├── dataset/
│   └── network_logs.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── anomaly_detection.py
│   ├── visualization.py
│   └── anomaly_explanation.py
│
├── outputs/
│   ├── anomaly_results.csv
│   ├── top_anomalies.csv
│   │
│   └── plots/
│       ├── isolation_forest.png
│       ├── lof.png
│       ├── pca_visualization.png
│       └── tsne_visualization.png
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. Project Modules

### 6.1 Data Preprocessing

File: `src/data_preprocessing.py`

This module prepares the network traffic dataset for machine learning.

Main operations:

- Loads the network traffic dataset.
- Selects a random sample of up to 10,000 records.
- Removes duplicate records.
- Replaces infinite values with missing values.
- Handles missing numerical and categorical values.
- Displays preprocessing diagnostics.

### 6.2 Feature Engineering

File: `src/feature_engineering.py`

This module creates additional features to improve network traffic analysis.

Features include:

- Total bytes transferred.
- Total packets transferred.
- Total network load.
- Source byte rate.
- Destination byte rate.
- Source packet rate.
- Destination packet rate.
- Requests per minute.
- Time-based features.

It also removes unnecessary columns and prepares numerical features for anomaly detection.

### 6.3 Anomaly Detection

File: `src/anomaly_detection.py`

This module applies machine learning algorithms to detect unusual network traffic patterns.

Main operations:

- Standardizes numerical features using StandardScaler.
- Applies Isolation Forest.
- Applies Local Outlier Factor.
- Calculates anomaly scores.
- Combines predictions from both algorithms.
- Classifies records as Normal, Potential Anomaly, or Anomaly.

### 6.4 Data Visualization

File: `src/visualization.py`

This module generates visual representations of the detected anomalies.

Visualizations include:

1. Isolation Forest visualization.
2. Local Outlier Factor visualization.
3. PCA visualization.
4. t-SNE visualization.

These visualizations help understand network traffic patterns and identify unusual records.

### 6.5 Anomaly Explanation

File: `src/anomaly_explanation.py`

This module provides explanations for detected anomalies.

Main operations:

- Calculates anomaly score rankings.
- Identifies important feature deviations.
- Determines whether feature values are higher or lower than normal reference values.
- Generates explanations for suspicious records.
- Exports the top 100 ranked anomalies into a CSV file.

## 7. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd Network_Anomaly_Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Run the Project

```bash
python main.py
```

## 8. Requirements

The project uses the following Python libraries:

- pandas
- numpy
- scikit-learn
- matplotlib

Install them using:

```bash
pip install pandas numpy scikit-learn matplotlib
```

Alternatively, install all dependencies using the provided `requirements.txt` file.

## 9. Output and Results

After successful execution, the system generates the following output files.

### CSV Results

**anomaly_results.csv**

Contains the complete anomaly detection results, including:

- Original numerical features.
- Isolation Forest predictions and scores.
- LOF predictions and scores.
- Anomaly count.
- Final anomaly classification.

**top_anomalies.csv**

Contains the top 100 ranked anomalies, including their anomaly scores and generated explanations.

### Visualizations

The `outputs/plots/` folder contains:

| File | Description |
|---|---|
| isolation_forest.png | Isolation Forest anomaly visualization |
| lof.png | Local Outlier Factor visualization |
| pca_visualization.png | PCA-based visualization |
| tsne_visualization.png | t-SNE-based visualization |

## 10. Sample Execution Results

The project was successfully executed using a sample of 10,000 network traffic records.

| Evaluation Metric | Result |
|---|---:|
| Total Records Processed | 10,000 |
| Total Features Generated | 46 |
| Isolation Forest Anomalies | 500 |
| LOF Anomalies | 500 |
| Combined Anomalies | 887 |
| Top Anomalies Exported | 100 |
| PCA Explained Variance | 35.29% |
| Missing Values | 0 |
| Infinite Values | 0 |

**Note:** These results represent one execution using the current dataset and model configuration. The number of detected anomalies is not an accuracy measurement. Independent evaluation metrics such as precision, recall and F1-score have not been calculated.

## 11. Conclusion

The Network Log Anomaly Detection System demonstrates the application of unsupervised machine learning techniques for identifying unusual patterns in network traffic data.

By combining Isolation Forest and Local Outlier Factor, the system provides two complementary approaches to anomaly detection.

The use of PCA and t-SNE helps visualize network traffic patterns, while the anomaly explanation module provides additional information about suspicious records.

The project demonstrates how machine learning can support network traffic analysis and help identify potentially unusual network activities.

## 