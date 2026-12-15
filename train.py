from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
import json
from pathlib import Path


import pandas as pd

from sklearn.model_selection import train_test_split
# AI-assisted (ChatGPT), checked by me.

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# AI-assisted (ChatGPT), checked by me.

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from prep import load_raw, clean_customers


# AI-assisted (ChatGPT), checked by me.

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = [
    "plan",
    "payment_mode"
]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"

# AI-assisted (ChatGPT), checked by me.

def split_data(df, features=FEATURES):
    X_train, X_test, y_train, y_test = train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42
    )

    return X_train, X_test, y_train, y_test

# AI-assisted (ChatGPT), checked by me.

def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):

    # Process numerical columns
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Process categorical columns
    categorical_pipeline = OneHotEncoder(
        handle_unknown="ignore"
    )

    # Combine both preprocessing methods
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical)
    ])

    # Combine preprocessing and ML model
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipe

# AI-assisted (ChatGPT), checked by me.
def evaluate(pipe, X_test, y_test):

    # Predict churn for testing customers
    pred = pipe.predict(X_test)

    # Calculate evaluation metrics
    results = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(
            precision_score(y_test, pred, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, pred, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, pred, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }

    return results

# AI-assisted (ChatGPT), checked by me.

# AI-assisted (ChatGPT), checked by me.
def group_report(y_true, y_pred, groups):

    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group_name, part in data.groupby("group", sort=True):

        customers = len(part)

        actual_churners = (part["actual"] == 1).sum()

        predicted_churners = (part["predicted"] == 1).sum()

        true_positives = (
            (part["actual"] == 1) &
            (part["predicted"] == 1)
        ).sum()

        actual_churn_pct = round(
            part["actual"].mean() * 100, 1
        )

        predicted_churn_pct = round(
            part["predicted"].mean() * 100, 1
        )

        recall = (
            round(true_positives / actual_churners, 3)
            if actual_churners > 0 else 0.0
        )

        rows.append({
            "group": group_name,
            "customers": customers,
            "actual_churn_pct": actual_churn_pct,
            "predicted_churn_pct": predicted_churn_pct,
            "recall": recall
        })

    return pd.DataFrame(rows).set_index("group")

def main():

    # Load and clean customer data
    df = clean_customers(load_raw("data/customers.csv"))

    # Split data into training and testing
    X_train, X_test, y_train, y_test = split_data(df)

    # Define four models
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

  
    # Train and evaluate every model
    metrics = {}
    trained_pipes = {}

    for name, model in models.items():

        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        results = evaluate(pipe, X_test, y_test)

        metrics[name] = results
        print(f"{name}: {results}")

        trained_pipes[name] = pipe

    # Your cross-validation code goes here
    # Keep your existing CV code unchanged.

    # AI-assisted (ChatGPT), checked by me.
    # Fairness analysis
    balanced_pred = trained_pipes["logistic_balanced"].predict(X_test)

    groups = df.loc[X_test.index, "area_type"]

    fairness = group_report(y_test, balanced_pred, groups)

    print("\nFairness Report:")
    print(fairness)


    # Five-fold cross-validation for balanced logistic regression
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    balanced_model = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    scores = cross_val_score(
        balanced_model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        f"5-fold CV F1: {scores.mean():.3f} "
        f"+/- {scores.std():.3f}"
    )

    # AI-assisted (ChatGPT), checked by me.
    # Data leakage experiment

    leakage_features = FEATURES + ["final_bill_raised"]

    X_train_leak, X_test_leak, y_train_leak, y_test_leak = (
        split_data(df, features=leakage_features)
    )

    leakage_model = LogisticRegression(max_iter=1000)

    leakage_pipe = build_pipeline(
        leakage_model,
        categorical=CATEGORICAL + ["final_bill_raised"]
    )

    leakage_pipe.fit(X_train_leak, y_train_leak)

    leakage_results = evaluate(
        leakage_pipe, X_test_leak, y_test_leak
    )

    metrics["leakage"] = leakage_results

    print(f"leakage: {leakage_results}")

    # Save all five model results
    output_dir = Path("out")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)


if __name__ == "__main__":
    main()

# AI-assisted (ChatGPT), checked by me.
def group_report(y_true, y_pred, groups):
    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group_name, part in data.groupby("group", sort=True):

        customers = len(part)

        actual_churners = (part["actual"] == 1).sum()

        predicted_churners = (part["predicted"] == 1).sum()

        true_positives = (
            (part["actual"] == 1) &
            (part["predicted"] == 1)
        ).sum()

        actual_churn_pct = round(
            part["actual"].mean() * 100, 1
        )

        predicted_churn_pct = round(
            part["predicted"].mean() * 100, 1
        )

        recall = (
            round(true_positives / actual_churners, 3)
            if actual_churners > 0 else 0.0
        )

        rows.append({
            "group": group_name,
            "customers": customers,
            "actual_churn_pct": actual_churn_pct,
            "predicted_churn_pct": predicted_churn_pct,
            "recall": recall
        })

    return pd.DataFrame(rows).set_index("group")
