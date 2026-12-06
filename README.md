# Credit Card Fraud Detection Using Machine Learning

## Project Overview
This project uses machine learning to detect fraudulent credit card transactions. It compares Logistic Regression, Decision Tree and Random Forest using Python.

## Research Aim
To develop and compare three machine learning models for detecting fraudulent credit card transactions using transaction behaviour features.

## Dataset
**Source:** [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/miadul/credit-card-fraud-detection-dataset)

The dataset contains 10,000 records and 10 features.

- Legitimate transactions: 9,849 (98.49%)
- Fraudulent transactions: 151 (1.51%)

## Machine Learning Models
1. Logistic Regression
2. Decision Tree
3. Random Forest

## Methodology
- Dataset loading and inspection using KaggleHub.
- Data cleaning and preprocessing.
- Exploratory data analysis and visualisations.
- Categorical encoding and numerical scaling.
- Stratified 80:20 training and testing split.
- Model training and performance comparison.

## Evaluation Metrics
Accuracy, precision, recall, F1-score, ROC-AUC and PR-AUC.

## Experimental Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 95.80% | 25.89% | 96.67% | 0.4085 |
| Decision Tree | 99.50% | 75.00% | 100% | 0.8571 |
| Random Forest | 99.50% | 100% | 66.67% | 0.8000 |

**Best-performing model:** Decision Tree.

## Technologies Used
- Python
- Jupyter Notebook / Google Colab
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- KaggleHub

## Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn kagglehub
