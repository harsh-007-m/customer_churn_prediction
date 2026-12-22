# Customer Churn Prediction

A machine learning project focused on identifying bank customers who are likely to churn, understanding the factors associated with customer attrition, and evaluating classification models through performance metrics and probability threshold tuning.

## Project Overview

Customer churn is an important challenge for retail banks. Losing existing customers can affect revenue, customer lifetime value, and long-term business growth.

This project uses customer demographic, financial, and behavioural attributes to predict whether a bank customer is likely to leave.

The project explores customer churn patterns through exploratory data analysis (EDA), compares multiple classification algorithms, and investigates how classification thresholds influence the trade-off between precision and recall.

## Objectives

- Explore customer characteristics and identify patterns associated with churn.
- Investigate the relationship between customer attributes and churn.
- Build and compare multiple machine learning classification models.
- Evaluate model performance using classification metrics and ROC-AUC.
- Examine the effect of probability threshold tuning on churn predictions.
- Identify influential features using model-based and permutation importance.

## Dataset

The dataset contains 10,000 customer records and 13 attributes, including:

| Feature | Description |
|---|---|
| CreditScore | Customer's credit score |
| Geography | Customer's geographical location |
| Gender | Customer's gender |
| Age | Customer's age |
| Tenure | Number of years as a bank customer |
| Balance | Customer's account balance |
| Num Of Products | Number of bank products held |
| Has Credit Card | Whether the customer owns a credit card |
| Is Active Member | Whether the customer is an active member |
| Estimated Salary | Customer's estimated salary |
| Churn | Target variable indicating whether the customer left |

`CustomerId` and `Surname` were excluded from model training as they do not provide meaningful predictive information in this analysis.

The target variable is binary:
- `0` – Customer stayed
- `1` – Customer churned

## Methodology

### 1. Exploratory Data Analysis

EDA was performed to understand the distribution of customer attributes and investigate their relationship with churn.

Key observations:

- **Age:** Customers who churned had a higher average age (44.84) than those who stayed (37.41).
- **Geography:** Germany recorded a churn rate of approximately 32.44%, compared with 16.15% in France and 16.67% in Spain.
- **Account Balance:** Churned customers had a higher average account balance.
- **Active Membership:** Inactive customers had a churn rate of 26.85%, compared with 14.27% among active customers.
- **Number of Products:** Customers holding three or four products showed substantially higher churn rates, although these groups had relatively few observations.

These findings represent associations in the dataset and do not establish causation.

### 2. Data Preprocessing

The preprocessing workflow included:

- Removing customer identifiers from the predictor variables.
- Encoding categorical features using one-hot encoding.
- Applying feature scaling where required.
- Using a stratified train-test split to preserve the target class distribution.
- Applying class weighting to account for the imbalance between churn and non-churn observations.

The dataset was divided into training and testing sets, with 8,000 training observations and 2,000 testing observations.

### 3. Model Development

Three classification algorithms were trained and evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

The models were compared using accuracy, precision, recall, F1-score, and ROC-AUC.

### 4. Classification Threshold Tuning

Different probability thresholds were tested to understand their effect on churn predictions.

Increasing the threshold generally improved precision while reducing recall. Lowering it helped identify more actual churners but also increased false positives.

A threshold of **0.5** was selected for the final Random Forest model as a reasonable balance between precision and recall among the configurations evaluated.

## Model Evaluation

### Model Comparison

| Model | Threshold | Precision (Churn) | Recall (Churn) | F1-score (Churn) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6 | 0.46 | 0.56 | 0.51 | 0.7771 |
| Decision Tree | 0.6 | 0.51 | 0.68 | 0.58 | 0.8379 |
| Random Forest | 0.5 | 0.60 | 0.65 | 0.62 | **0.8635** |

Random Forest achieved the highest ROC-AUC and the highest churn F1-score among the selected configurations.

### Final Model: Random Forest

The Random Forest classifier was selected as the final model, using a classification threshold of 0.5.

**Performance on the test set:**

| Metric | Score |
|---|---:|
| Accuracy | 0.84 |
| Precision (Churn) | 0.60 |
| Recall (Churn) | 0.65 |
| F1-score (Churn) | 0.62 |
| ROC-AUC | 0.8635 |
| Average Precision | 0.6946 |

**Confusion Matrix:**

| | Predicted: Stayed | Predicted: Churned |
|---|---:|---:|
| Actual: Stayed | 1415 | 178 |
| Actual: Churned | 143 | 264 |

The model correctly identified 264 of the 407 customers who actually churned. It also correctly classified 1,415 customers who stayed.

### Feature Importance

Random Forest's built-in feature importance identified the following as the most influential predictors:

1. Age
2. Number of Products
3. Balance
4. Estimated Salary
5. Credit Score

Permutation importance was also calculated to evaluate how shuffling individual features affected model performance.

Age, Number of Products, and Balance remained the three most influential features across both methods.

Features such as Tenure, Estimated Salary, Credit Score, and Has Credit Card showed little or no measurable contribution under the permutation importance evaluation.

Feature importance indicates predictive usefulness, not a causal relationship with customer churn.

## Limitations

- The dataset contains an imbalanced target distribution, with fewer churn observations than non-churn observations.
- Classification threshold selection involves a trade-off between missed churners and false positives. The selected threshold is provisional and would benefit from validation against actual business costs.
- Feature importance does not establish causal relationships.
- The test set was used repeatedly during model and threshold comparisons. An additional untouched holdout set or cross-validation would provide a more independent estimate of generalisation performance.
- Model performance may differ when applied to customer populations outside the dataset.

## Technologies Used

- **Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualisation:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook

## Repository Structure

```text
customer_churn_prediction/
│
├── Customer_Churn_Model.ipynb
├── README.md
└── requirements.txt
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/harsh-007-m/customer_churn_prediction.git
cd customer_churn_prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

Open `Customer_Churn_Model.ipynb` in Jupyter Notebook or Google Colab and execute the cells sequentially.

Make sure the dataset is available at the file path specified in the notebook's data-loading cell.

## Future Improvements

- Perform cross-validation and more systematic hyperparameter tuning.
- Evaluate probability calibration.
- Investigate feature interactions and model interpretability using SHAP.
- Evaluate threshold selection using explicit business cost assumptions.
- Test the model on additional customer data to assess generalisation.

---

**Project Focus:** Exploratory Data Analysis | Classification | Customer Churn | Model Evaluation | Threshold Tuning | Feature Importance
