# Credit Card Fraud Detection Using Machine Learning

## Project Overview

This project investigates the use of machine learning to identify fraudulent credit card transactions based on transaction behaviour. It compares three supervised classification algorithms: Logistic Regression, Decision Tree and Random Forest.

The implementation uses Python and a Kaggle dataset containing 10,000 transaction records and 10 variables. The target variable, `is_fraud`, identifies legitimate transactions (`0`) and fraudulent transactions (`1`).

## Research Aim

To develop and compare three machine learning models for detecting fraudulent credit card transactions using transaction behaviour features.

## Dataset

**Source:** [Credit Card Fraud Detection Dataset on Kaggle](https://www.kaggle.com/datasets/miadul/credit-card-fraud-detection-dataset)

The dataset contains the following variables:

| Feature | Description |
|---|---|
| `transaction_id` | Transaction identifier |
| `amount` | Transaction amount |
| `transaction_hour` | Hour when the transaction occurred |
| `merchant_category` | Merchant category |
| `foreign_transaction` | Indicates whether the transaction was foreign |
| `location_mismatch` | Indicates a transaction location mismatch |
| `device_trust_score` | Device trust score |
| `velocity_last_24h` | Transaction activity during the previous 24 hours |
| `cardholder_age` | Cardholder age |
| `is_fraud` | Target variable indicating legitimate or fraudulent transactions |

### Class Distribution

- Legitimate transactions: 9,849 (98.49%)
- Fraudulent transactions: 151 (1.51%)

The dataset is imbalanced, so the project considers fraud-specific metrics such as precision, recall, F1-score and PR-AUC rather than relying only on accuracy.

The `transaction_id` column is excluded from model training because it is an identifier rather than a behavioural feature.

## Machine Learning Models

The project implements and compares three classification algorithms:

1. **Logistic Regression** - estimates the probability that a transaction belongs to the fraud class.
2. **Decision Tree** - classifies transactions using a sequence of feature-based decision rules.
3. **Random Forest** - combines predictions from multiple decision trees.

## Methodology

The notebook follows these stages:

1. Import the required Python libraries.
2. Download the dataset from Kaggle using KaggleHub.
3. Load and inspect the transaction data.
4. Check data types, missing values, duplicate records and descriptive statistics.
5. Perform exploratory data analysis using charts and a correlation heatmap.
6. Separate the target variable from the input features and exclude the transaction identifier.
7. Preprocess numerical and categorical features.
8. Split the data into training and testing sets using an 80:20 stratified split.
9. Train the three machine learning models.
10. Evaluate and compare their performance.

Numerical features are imputed and scaled. The categorical `merchant_category` feature is imputed and one-hot encoded. Preprocessing is applied through the model pipelines.

## Exploratory Data Analysis

The notebook includes visualisations of:

- Legitimate and fraudulent transaction counts and proportions.
- Transaction amount distributions by class.
- Transaction counts by hour.
- Transactions by merchant category.
- Numerical feature distributions across transaction classes.
- Correlations between numerical features and the fraud target.
- Foreign transactions and location mismatches by fraud class.

These visualisations are used to explore patterns in the dataset. They show associations and should not be interpreted as proof that any feature causes fraud.

## Model Evaluation

The models are evaluated using the following measures:

| Metric | Meaning |
|---|---|
| Accuracy | Proportion of all predictions that are correct |
| Precision | Proportion of predicted fraud cases that are actually fraudulent |
| Recall | Proportion of actual fraud cases correctly identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish between the two classes across thresholds |
| PR-AUC | Area under the precision-recall curve |

The notebook also produces confusion matrices, classification reports, ROC curves, precision-recall curves and model comparison charts.

## Experimental Results

The following results were obtained on the current stratified test set:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9580 | 0.2589 | 0.9667 | 0.4085 | 0.9933 | 0.7364 |
| Decision Tree | 0.9950 | 0.7500 | 1.0000 | 0.8571 | 1.0000 | 0.9970 |
| Random Forest | 0.9950 | 1.0000 | 0.6667 | 0.8000 | 0.9999 | 0.9961 |

### Best-Performing Model

Decision Tree was selected as the best-performing model based on its F1-score, recall and PR-AUC. It identified all 30 fraudulent transactions in the test set, while incorrectly classifying 10 legitimate transactions as fraudulent.

Random Forest achieved perfect precision but identified 20 of the 30 fraudulent transactions. Logistic Regression identified 29 fraud cases but generated 83 false positives.

These findings apply to this dataset and test split. The test set contains only 30 fraudulent transactions, so the results should be interpreted cautiously and validated further.

## Technologies and Libraries

- Python
- Jupyter Notebook or Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- KaggleHub

## Installation

Install the required libraries using:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn kagglehub
```

## How to Run

1. Clone or download this repository.
2. Install the required Python libraries.
3. Open `Credit_Card_Fraud_Detection.ipynb` in Jupyter Notebook, JupyterLab or Google Colab.
4. Run the notebook cells in order.
5. The dataset is downloaded from Kaggle using KaggleHub.
6. If prompted, complete the Kaggle authentication required to access the dataset.
7. Review the generated visualisations, evaluation metrics and model comparisons.

## Repository Structure

```text
credit-card-fraud-detection-ml/
│
├── Credit_Card_Fraud_Detection.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

The dataset is downloaded by the notebook. It does not need to be committed to the repository if the Kaggle download process is used.

## Limitations and Future Work

- The dataset contains only 151 fraudulent transactions.
- The test set contains only 30 fraudulent transactions, making fraud-related metrics sensitive to individual predictions.
- The experiment uses a single stratified train-test split.
- The dataset may not represent the full range of transaction patterns found in real payment systems.
- High ROC-AUC or accuracy on this dataset does not guarantee equivalent performance in real-world use.

Future work could evaluate the models using repeated stratified cross-validation, larger and more varied datasets, classification threshold tuning and additional methods for handling class imbalance.

## Academic Context

This project was developed for the CPU5006 Artificial Intelligence group scientific paper and conference presentation assessment. The Python implementation supports the research by demonstrating and comparing machine learning approaches to credit card fraud detection.
