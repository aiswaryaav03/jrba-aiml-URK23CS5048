
# AI-assisted (ChatGPT), checked by me.

import re
import sys

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


# AI-assisted (ChatGPT), checked by me.
def clean_text(text):

    # Convert everything into lowercase
    text = text.lower()

    # Replace characters other than letters, digits and spaces
    text = re.sub(r"[^a-z0-9 ]", " ", text)

    # Replace repeated spaces with one space
    text = re.sub(r"\s+", " ", text)

    # Remove spaces from the beginning and end
    return text.strip()

# AI-assisted (ChatGPT), checked by me.
def build_text_model():

    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),

        ("nb", MultinomialNB(alpha=0.1))
    ])

# AI-assisted (ChatGPT), checked by me.
def train_and_evaluate(df):

    # Split the text and category columns
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42
    )

    # Build the text classification model
    model = build_text_model()

    # Train using training data only
    model.fit(X_train, y_train)

    # Predict categories for testing tickets
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "macro_f1": round(
            f1_score(
                y_test,
                predictions,
                average="macro"
            ), 3
        )
    }

    return model, metrics, X_test, y_test

# AI-assisted (ChatGPT), checked by me.
def top_words(model, category, n=5):

    # Get the trained Naive Bayes model
    nb = model.named_steps["nb"]

    # Get all words and word pairs
    feature_names = model.named_steps["tfidf"].get_feature_names_out()

    # Find the index of the requested category
    class_index = list(nb.classes_).index(category)

    # Get word importance scores for that category
    scores = nb.feature_log_prob_[class_index]

    # Sort by highest score, then alphabetically
    sorted_indices = sorted(
        range(len(scores)),
        key=lambda i: (-scores[i], feature_names[i])
    )

    # Return the top n words
    return [feature_names[i] for i in sorted_indices[:n]]

# AI-assisted (ChatGPT), checked by me.

# AI-assisted (ChatGPT), checked by me.
def predict_ticket(model, text, min_confidence=0.5):

    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()

    category = str(
        model.named_steps["nb"].classes_[best_index]
    )

    raw_probability = float(probabilities[best_index])

    if raw_probability < min_confidence:
        category = "needs_human"

    return category, round(raw_probability, 2)

# AI-assisted (ChatGPT), checked by me.
def main(argv=None):

    # Read command-line arguments
    args = sys.argv[1:] if argv is None else argv

    # Handle missing ticket text
    if not args:
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    # Combine the entered text
    text = " ".join(args)

    # Load the complete ticket dataset
    df = pd.read_csv("data/tickets.csv")

    # Build and train the model using all tickets
    model = build_text_model()
    model.fit(df["text"], df["category"])

    # Predict the ticket category
    category, probability = predict_ticket(model, text)

    # Print the result
    if category == "needs_human":
        print(
            f"needs_human ({probability:.2f}) - "
            "send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
