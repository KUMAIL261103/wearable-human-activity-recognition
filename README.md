# Wearable Human Activity Recognition

**Machine Learning | Deep Learning | Sensor Data | Human Activity Recognition**

A machine learning project for recognising human physical activities using wearable accelerometer sensor data. The project implements and compares three approaches: K-Means clustering, Random Forest classification, and a 1D Convolutional Neural Network (CNN).

## Overview

Human Activity Recognition (HAR) aims to automatically identify physical activities from sensor measurements collected by wearable devices.

This project uses accelerometer measurements from two sensor locations:

- **Back sensor:** X, Y and Z acceleration.
- **Thigh sensor:** X, Y and Z acceleration.

The objective is to develop and evaluate machine learning pipelines capable of distinguishing different human activities while considering generalisation to previously unseen subjects.

The project was developed as part of the COMP6246 Machine Learning Technologies coursework at the University of Southampton.

## Activities Recognised

The final classification pipeline considers seven activity classes:

| Label | Activity |
| --- | --- |
| 1 | Walking |
| 2 | Running |
| 3 | Shuffling |
| 6 | Standing |
| 7 | Sitting |
| 8 | Lying |
| 9 | Combined Stairs |

Cycling activities are excluded, while ascending and descending stairs are combined into a single class.

## Machine Learning Approaches

Three different machine learning paradigms are implemented and compared.

### 1. K-Means Clustering

An unsupervised learning approach that groups activity windows based on their extracted sensor features.

- Feature-based representation.
- Feature scaling.
- Cluster-to-activity label mapping.
- Hyperparameter optimisation using cluster count and initialisation strategies.
- Evaluation using classification metrics and silhouette score.

### 2. Random Forest

A supervised ensemble learning approach using engineered features extracted from accelerometer windows.

- Baseline model using 10 features.
- Fine-tuned model using up to 20 features.
- Grid search over tree depth, minimum samples per leaf and class weighting.
- Final model trained using 300 decision trees.
- Feature importance analysis.

### 3. Convolutional Neural Network (1D CNN)

A deep learning approach that learns temporal patterns directly from raw sensor measurements.

- Input representation: 100 time samples × 6 sensor channels.
- Multiple convolutional blocks.
- Max pooling and dropout regularisation.
- Adam optimiser and sparse categorical cross-entropy.
- Sequential hyperparameter optimisation.
- Five-fold subject-independent validation.

## Data Processing Pipeline

The implementation follows these stages:

1. **Data Exploration:** Analyse sensor distributions, class imbalance, correlations, sampling frequencies and data quality.
2. **Data Cleaning:** Investigate sensor anomalies, remove invalid observations, detect flatlines, apply Hampel filtering and clip extreme sensor values.
3. **Label Processing:** Remove cycling activities and merge ascending and descending stairs.
4. **Windowing:** Generate 2-second sliding windows with a 1-second overlap (50 Hz sampling frequency, 100 samples per window).
5. **Feature Engineering:** Extract posture, movement intensity, oscillation, rhythm and sensor coordination features.
6. **Model Training:** Train and fine-tune K-Means, Random Forest and CNN pipelines.
7. **Evaluation:** Compare classification performance, confusion matrices, class-wise errors and generalisation to unseen subjects.

## Validation Strategy

To prevent subject-level data leakage, five-fold GroupKFold cross-validation is used for model validation.

Subjects are assigned exclusively to either the training or validation partition within each fold. This ensures that validation performance measures generalisation to subjects not encountered during training.

The independent test set is reserved for final model evaluation and is not used for hyperparameter tuning or feature selection.

## Results

The following are the reported results from the experiments.

### Validation Performance

| Model | Validation Macro-F1 |
| --- | ---: |
| K-Means | 0.7773 |
| Random Forest | 0.834 |
| 1D CNN | 0.801 |

### Independent Test Performance

| Model | Test Accuracy | Test Macro-F1 |
| --- | ---: | ---: |
| K-Means | 0.886 | 0.754 |
| Random Forest | 0.906 | 0.821 |

Random Forest was selected as the preferred deployment candidate based on its overall classification performance and balance across activity classes.

**Note:** See the accompanying experimental report for the full evaluation, confusion matrices and class-wise analysis.

## Repository Structure

```text
wearable-human-activity-recognition/
│
├── Source_code.ipynb
├── requirements.txt
├── README.md
├── .gitignore
│
├── Dataset/                  # Not tracked by Git
│   ├── *.csv                 # Training subjects
│   └── test-set/             # Independent test subjects
│       └── *.csv
│
└── saved_models/             # Generated model artifacts
    ├── harth_kmeans_best.joblib
    ├── harth_random_forest_best.joblib
    ├── harth_cnn_best.keras
    └── harth_cnn_best.joblib
```

The dataset and generated model files are excluded from version control.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/KUMAIL261103/wearable-human-activity-recognition.git

cd wearable-human-activity-recognition
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

On Linux/macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Obtain the dataset ZIP file from the relevant coursework source and extract it into the project directory.

Arrange the CSV files as follows:

```text
Dataset/
├── S001.csv
├── S002.csv
├── ...
└── test-set/
    ├── ...
```

The notebook expects the training CSV files directly inside `Dataset/` and the independent test CSV files inside `Dataset/test-set/`.

**Important:** The dataset is not included in this repository. You must obtain it separately.

### 5. Run the notebook

```bash
jupyter notebook Source_code.ipynb
```

Execute the notebook cells sequentially to reproduce the data exploration, preprocessing, model training and evaluation pipelines.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

## Limitations

- The dataset contains substantial class imbalance.
- Shuffling and combined stairs remain challenging activities to distinguish.
- Sensor quality varies between subjects.
- CNN training and hyperparameter optimisation are computationally expensive.
- Performance on unseen subjects may differ from validation performance.

## Acknowledgements

The coursework dataset is based on the HARTH human activity recognition research dataset, with modifications and synthetic data additions for the COMP6246 assessment.

Reference:

Logacjov, A., Bach, K., Kongsvold, A., Bårdstu, H. B., & Mork, P. J. (2021). *HARTH: A Human Activity Recognition Dataset for Machine Learning*. Sensors, 21(23), 7853.

<https://doi.org/10.3390/s21237853>

---

**Disclaimer:** This repository contains an academic machine learning project. The dataset is subject to its original access and usage conditions.
