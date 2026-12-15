
import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train

from pathlib import Path

@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(
        prep.load_raw("data/customers.csv")
    )


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]
def test_threshold_custom_value():
    assert ml_utils.apply_threshold(
        [0.3, 0.29], 0.3
    ) == [1, 0]

def test_clean_text():
    assert tickets.clean_text(
        "Net NOT working!!"
    ) == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)

    model = train.DummyClassifier(
        strategy="most_frequent"
    )

    pipe = train.build_pipeline(model).fit(
        X_train, y_train
    )

    assert train.evaluate(
        pipe, X_test, y_test
    )["accuracy"] == 0.733


# ---- my own tests below ----

# Bug 2: encode_labels tests

def test_encode_labels_case_and_spaces():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]


def test_encode_labels_invalid_value():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])

# Bug 3: Check that scaling uses training data only

def test_split_and_scale_uses_training_data_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)

    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3

    # Training data should have a mean of approximately zero
    assert a.mean(axis=0).tolist() == pytest.approx(
        [0.0, 0.0], abs=1e-6
    )

# Bug 4: Test confusion matrix counts

def test_confusion_counts():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.confusion_counts(
        y_true, y_pred
    ) == (3, 1, 2, 2)
# Bug 5: Test precision and recall when denominator is zero

def test_precision_recall_zero_division():
    assert ml_utils.precision_recall(
        [1, 1, 0],
        [0, 0, 0]
    ) == (0.0, 0.0)


# Bug 6: Test the harmonic mean F1 formula

def test_f1_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667

    assert ml_utils.f1(0.667, 0.5) == 0.572

    assert ml_utils.f1(0, 0) == 0.0

# AI-assisted (ChatGPT), checked by me.

# Test 12: Check churn rates by payment mode
def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")

    assert rates.to_dict() == pytest.approx({
        "AutoPay": 15.9,
        "Cash": 37.9,
        "UPI": 23.8
    })


# Test 13: Check group fairness report
def test_group_report():
    report = train.group_report(
        [1, 0, 0, 1, 1],
        [1, 1, 0, 0, 1],
        ["B", "A", "A", "B", "B"]
    )

    assert list(report.index) == ["A", "B"]
    assert report.loc["A", "recall"] == 0.0
    assert report.loc["B", "recall"] == pytest.approx(0.667)


# Test 14: Check ticket prediction
def test_predict_ticket_returns_plain_string():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)

    category, probability = tickets.predict_ticket(
        model, "Net not working since morning"
    )

    assert category == "no_connection"
    assert type(category) is str
    assert 0.0 <= probability <= 1.0


# Test 15: Check prep main output and generated files
def test_prep_main_outputs(tmp_path, monkeypatch, capsys):
    customers_path = Path("data/customers.csv").resolve()

    monkeypatch.chdir(tmp_path)

    result = prep.main([str(customers_path)])

    captured = capsys.readouterr()

    assert result == 0

    assert captured.out.strip().splitlines() == [
        "Raw rows: 621",
        "Clean rows: 600",
        "Churn rate: 26.3%",
        "Missing avg_speed_mbps: 31"
    ]

    assert (tmp_path / "out" / "customers_clean.csv").is_file()
    assert (tmp_path / "out" / "eda.png").is_file()
