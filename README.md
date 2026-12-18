# 🏦 Bank Customer Churn Prediction Using Machine Learning

## Project Overview

Customer churn is a significant challenge for banking institutions. Retaining existing customers is important for maintaining customer relationships and reducing potential revenue loss.

This project uses Machine Learning to predict whether a bank customer is likely to leave the bank based on demographic, financial, and behavioral information.

Multiple classification algorithms were trained and evaluated to identify a suitable model for customer churn prediction.

An interactive web application was developed using Streamlit to allow users to enter customer details and receive churn predictions.

---

## Problem Statement

Banks face challenges in identifying customers who are likely to discontinue their services.

Without early identification, banks may lose valuable customers and miss opportunities to improve customer retention.

The objective of this project is to develop a machine learning model that identifies customers at risk of churning, enabling banks to make more informed retention decisions.

---

## Project Objectives

- Analyze customer demographic and financial information.
- Perform exploratory data analysis (EDA).
- Identify factors associated with customer churn.
- Handle class imbalance using class weighting.
- Train and compare multiple classification algorithms.
- Optimize model performance using hyperparameter tuning.
- Evaluate models using appropriate classification metrics.
- Develop an interactive Streamlit application.
- Predict customer churn probabilities.

---

## Dataset Description

The dataset is collected from [Kaggle](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset) and contains information about bank customers, including their banking activity, demographic details, and account information.

### Features

| Feature | Description |
|---------|-------------|
| credit_score | Customer's credit score |
| country | Country of residence |
| gender | Customer's gender |
| age | Customer's age |
| tenure | Number of years as a bank customer |
| balance | Customer's account balance |
| products_number | Number of banking products used |
| credit_card | Whether the customer has a credit card |
| active_member | Whether the customer is an active member |
| estimated_salary | Estimated customer salary |
| churn | Whether the customer left the bank |

### Target Variable

The target variable is `churn`.

- **0:** Customer stays with the bank.
- **1:** Customer leaves the bank.

This is a binary classification problem.

---

## Technologies Used

### Programming Language
- Python

### Libraries
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

### Development Tools
- Jupyter Notebook
- Git
- GitHub

---

## Project Workflow

### 1. Data Preprocessing

The following preprocessing operations were performed:

- Removed the `customer_id` column.
- Encoded categorical variables.
- Applied one-hot encoding to the `country` feature.
- Separated independent features and the target variable.
- Split the dataset into training and testing sets.
- Applied feature scaling for Logistic Regression.

### 2. Exploratory Data Analysis

Exploratory data analysis was conducted to understand customer characteristics and identify potential relationships between features and churn.

Analysis included:

- Feature distributions
- Customer churn distribution
- Correlation analysis
- Customer demographic characteristics
- Banking activity patterns

### 3. Handling Class Imbalance

The dataset contains approximately:

- 80% non-churned customers
- 20% churned customers

Class weighting was used to address this imbalance.

Experiments were conducted with both standard and balanced classification models.

### 4. Model Training

The following machine learning algorithms were implemented:

1. Logistic Regression
2. Balanced Logistic Regression
3. Decision Tree Classifier
4. Balanced Decision Tree Classifier
5. Random Forest Classifier
6. Balanced Random Forest Classifier

### 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Particular attention was given to Class 1 performance because identifying customers likely to churn is an important business objective.

---

## Model Performance Comparison

The following results were obtained before hyperparameter tuning.

| Model | Accuracy | Class 1 Precision | Class 1 Recall | Class 1 F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 81% | 0.55 | 0.20 | 0.29 |
| Balanced Logistic Regression | 72% | 0.38 | 0.71 | 0.50 |
| Decision Tree | 78% | 0.45 | 0.52 | 0.48 |
| Balanced Decision Tree | 74% | 0.41 | **0.83** | 0.55 |
| Random Forest | **87%** | **0.76** | 0.47 | 0.58 |
| Balanced Random Forest | 82% | 0.54 | 0.74 | **0.62** |

### Key Observations

- Random Forest achieved the highest accuracy.
- Balanced Decision Tree achieved the highest churn recall.
- Balanced Random Forest achieved the highest Class 1 F1-score.
- Class weighting improved churn recall but often reduced overall accuracy.

---

## Hyperparameter Tuning

RandomizedSearchCV was used to optimize the Random Forest model.

### Best Hyperparameters

```python
{
    'n_estimators': 300,
    'min_samples_split': 5,
    'min_samples_leaf': 5,
    'max_features': 'sqrt',
    'max_depth': 20,
    'class_weight': 'balanced_subsample'
}
```

### Cross-Validation

- Cross-validation folds: 5
- RandomizedSearchCV iterations: 30
- Total model fits: 150
- Best Cross-Validation F1-score: 0.6297

### Tuned Random Forest Performance

| Metric | Score |
|---|---:|
| Accuracy | 85.3% |
| Class 1 Precision | 0.62 |
| Class 1 Recall | 0.64 |
| Class 1 F1-score | 0.63 |
| Macro F1-score | 0.77 |
| Training Accuracy | 92.8% |

### Confusion Matrix

```text
[[1453  154]
 [ 140  253]]
```

### Interpretation

The tuned model correctly identified:

- 1,453 customers who did not churn.
- 253 customers who churned.

It incorrectly classified:

- 154 non-churned customers as churned.
- 140 churned customers as non-churned.

The tuned Random Forest achieved a balance between precision and recall, improving Class 1 F1-score compared with the earlier Random Forest configurations.

---

## Streamlit Web Application

An interactive Streamlit application provides a user-friendly interface for customer churn prediction.

### Application Features

- Enter customer demographic information.
- Select country and gender.
- Enter banking details.
- Automatically preprocess input features.
- Predict whether a customer is likely to churn.
- Display estimated churn probability.
- Show a customer risk indicator.

### User Inputs

The application accepts:

1. Credit Score
2. Gender
3. Age
4. Tenure
5. Account Balance
6. Number of Products
7. Country
8. Credit Card Status
9. Active Member Status
10. Estimated Salary

---

## Project Structure

A suggested project structure is:

```text
Bank_Customer_Churn_Prediction/
│
├── app.py
├── best_churn_model.pkl
├── feature_names.pkl
├── requirements.txt
├── README.md
│
└── notebooks/
    └── customer_churn_prediction.ipynb
```

---

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/atulgv/Bank_Customer_Churn_Prediction.git

cd Bank_Customer_Churn_Prediction
```

Replace the repository URL with your actual GitHub repository URL.

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

---

## Business Applications

The prediction system could help financial institutions:

- Identify customers at risk of leaving.
- Prioritize customer retention efforts.
- Support targeted engagement strategies.
- Analyze customer behavior.
- Make data-driven retention decisions.

Predictions should be treated as decision-support information rather than certainty about future customer behavior.

---

## Author

**Atul Gaurav**

GitHub: [atulgv](https://github.com/atulgv)

---

## Support

If you find this project useful, consider giving the repository a star!
