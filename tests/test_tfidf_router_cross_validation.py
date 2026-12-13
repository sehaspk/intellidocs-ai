
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from tests.test_query_router_robustness_v3 import (
    TEST_CASES as DEVELOPMENT_CASES,
)

from tests.test_query_router_holdout_evaluation import (
    TEST_CASES as HOLDOUT_CASES,
)


RANDOM_STATE = 42
FOLDS = 5
MINIMUM_PRECISION = 0.70


def normalize_label(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, int):
        return bool(value)

    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")

    if text in {
        "true", "yes", "1", "positive",
        "responsibility", "customer_responsibility",
        "customer", "responsibility_query",
    }:
        return True

    if text in {
        "false", "no", "0", "negative",
        "non_responsibility", "not_responsibility",
        "general", "non_responsibility_query",
    }:
        return False

    raise ValueError(f"Unknown label: {value}")


def normalize_cases(cases, dataset_name):
    if isinstance(cases, dict):
        if "query" in cases or "text" in cases:
            cases = [cases]
        else:
            cases = list(cases.items())

    normalized = []

    for index, item in enumerate(cases, start=1):

        if isinstance(item, dict):
            query = item.get("query", item.get("text"))

            label = None
            for key in (
                "expected",
                "label",
                "is_responsibility",
                "expected_label",
                "responsibility",
            ):
                if key in item:
                    label = item[key]
                    break

            if query is None or label is None:
                raise ValueError(
                    f"{dataset_name}, case {index}: "
                    "query or label missing."
                )

        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            first, second = item[0], item[1]

            if isinstance(first, bool):
                label, query = first, second
            else:
                query, label = first, second

        else:
            raise ValueError(
                f"{dataset_name}, case {index}: invalid format."
            )

        normalized.append({
            "query": str(query),
            "expected": normalize_label(label),
        })

    if not normalized:
        raise ValueError(f"{dataset_name} is empty.")

    return normalized


def calculate_metrics(actual, predicted):
    tp = sum(a and p for a, p in zip(actual, predicted))
    fp = sum((not a) and p for a, p in zip(actual, predicted))
    tn = sum((not a) and (not p) for a, p in zip(actual, predicted))
    fn = sum(a and (not p) for a, p in zip(actual, predicted))

    accuracy = (tp + tn) / len(actual)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def print_metrics(title, metrics):
    print(f"\n{title}")
    print("-" * 60)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:<12}: {value:.4f}")
        else:
            print(f"{key:<12}: {value}")


def build_model():
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                sublinear_tf=True,
                strip_accents="unicode",
            ),
        ),
        (
            "character",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
            ),
        ),
    ])

    return Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ])


def choose_threshold(actual, probabilities):
    """
    Select a threshold using out-of-fold development predictions only.
    Prefer F1 while maintaining minimum precision.
    """
    candidates = sorted(set(probabilities.tolist()))

    valid = []
    all_options = []

    for threshold in candidates:
        predictions = probabilities >= threshold
        metrics = calculate_metrics(actual, predictions)

        option = {
            "threshold": float(threshold),
            "metrics": metrics,
        }

        all_options.append(option)

        if metrics["Precision"] >= MINIMUM_PRECISION:
            valid.append(option)

    options = valid if valid else all_options

    best = max(
        options,
        key=lambda item: (
            item["metrics"]["F1"],
            item["metrics"]["Recall"],
            item["threshold"],
        ),
    )

    return best["threshold"], best["metrics"], bool(valid)


def main():
    print("=" * 80)
    print("TF-IDF QUERY ROUTER - CROSS-VALIDATION EXPERIMENT")
    print("=" * 80)

    development = normalize_cases(
        DEVELOPMENT_CASES, "Development dataset"
    )

    holdout = normalize_cases(
        HOLDOUT_CASES, "Holdout dataset"
    )

    x_train = [item["query"] for item in development]
    y_train = np.array(
        [item["expected"] for item in development],
        dtype=int,
    )

    x_holdout = [item["query"] for item in holdout]
    y_holdout = np.array(
        [item["expected"] for item in holdout],
        dtype=int,
    )

    print(f"\nDevelopment examples: {len(x_train)}")
    print(f"Holdout examples:     {len(x_holdout)}")
    print(f"Cross-validation folds: {FOLDS}")

    model = build_model()

    splitter = StratifiedKFold(
        n_splits=FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    print("\nGenerating out-of-fold development predictions...")

    oof_probabilities = cross_val_predict(
        model,
        x_train,
        y_train,
        cv=splitter,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    oof_predictions = oof_probabilities >= 0.5

    default_metrics = calculate_metrics(
        y_train,
        oof_predictions,
    )

    print_metrics(
        "DEVELOPMENT - OUT-OF-FOLD AT THRESHOLD 0.50",
        default_metrics,
    )

    threshold, selected_metrics, precision_met = choose_threshold(
        y_train,
        oof_probabilities,
    )

    print(f"\nSelected threshold: {threshold:.4f}")
    print("Minimum precision requirement met:", precision_met)

    print_metrics(
        "DEVELOPMENT - OUT-OF-FOLD SELECTED THRESHOLD",
        selected_metrics,
    )

    print("\nTraining final model on all development examples...")

    model.fit(x_train, y_train)

    holdout_probabilities = model.predict_proba(x_holdout)[:, 1]

    holdout_default_predictions = holdout_probabilities >= 0.5
    holdout_selected_predictions = holdout_probabilities >= threshold

    default_holdout_metrics = calculate_metrics(
        y_holdout,
        holdout_default_predictions,
    )

    selected_holdout_metrics = calculate_metrics(
        y_holdout,
        holdout_selected_predictions,
    )

    print_metrics(
        "HOLDOUT - THRESHOLD 0.50",
        default_holdout_metrics,
    )

    print_metrics(
        "HOLDOUT - CROSS-VALIDATED THRESHOLD",
        selected_holdout_metrics,
    )

    print("\nHOLDOUT THRESHOLD COMPARISON")
    print("=" * 65)
    print(
        f"{'Metric':<15}"
        f"{'0.50':>15}"
        f"{'Selected':>15}"
    )
    print("-" * 45)

    for metric in ("Accuracy", "Precision", "Recall", "F1"):
        print(
            f"{metric:<15}"
            f"{default_holdout_metrics[metric]:>15.4f}"
            f"{selected_holdout_metrics[metric]:>15.4f}"
        )

    print("\nHOLDOUT CLASSIFICATION DETAILS")
    print("=" * 80)

    for item, probability, default_prediction, selected_prediction in zip(
        holdout,
        holdout_probabilities,
        holdout_default_predictions,
        holdout_selected_predictions,
    ):
        expected = item["expected"]

        if default_prediction != selected_prediction:
            print(f"\nQuery: {item['query']}")
            print(f"Expected: {expected}")
            print(f"Probability: {probability:.4f}")
            print(f"At 0.50: {bool(default_prediction)}")
            print(f"At selected threshold: {bool(selected_prediction)}")

    print("\nEXPERIMENT COMPLETED")
    print("No production files were modified.")


if __name__ == "__main__":
    main()
