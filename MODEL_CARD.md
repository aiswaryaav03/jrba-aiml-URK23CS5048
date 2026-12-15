
# 1. What the model does

This project builds a machine learning model to predict whether a customer of Malligai Fibernet is likely to leave the broadband service. It compares four models: Dummy Classifier, Logistic Regression, Balanced Logistic Regression and Decision Tree. The purpose is to help the company identify customers who may need retention support.

# 2. Data

The dataset contains 600 cleaned customer records after data preparation. The target column is churned, where 1 represents a customer who left and 0 represents a customer who stayed. The data was divided into 75% training data and 25% testing data using stratified splitting with random_state=42. Numerical and categorical features were processed using a scikit-learn pipeline. Customer ID, area, area type and final bill status were excluded from the normal model features.

# 3. Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage Experiment | 0.993 | 1.000 | 0.975 | 0.987 |

The five-fold cross-validation F1-score of Balanced Logistic Regression was 0.527 ± 0.055. The leakage experiment is not a valid model for real deployment.

# 4. Fairness check

The model was evaluated separately for Rural and Urban customers. Rural customers had a recall of 0.500, while Urban customers had a recall of 0.682. The difference indicates that the model identifies a smaller proportion of Rural customers who actually leave. Although area type was not used as a model feature, other customer characteristics may contribute to this difference. The company should investigate this performance gap and monitor both groups before using the model.

# 5. Limitations and safe use

The dataset contains only a limited number of customer records, so model performance may change with new data. The predictions show patterns in customer behaviour but cannot guarantee that a customer will leave. The model should only support customer retention activities and should not make automatic decisions about pricing, service access or customer treatment. Human review is necessary before contacting customers or making decisions. The leakage experiment uses final_bill_raised, which can reveal information about an already initiated disconnection. This feature must not be used for future churn prediction.
