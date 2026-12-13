
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression

from tests.test_query_router_robustness_v3 import (
    TEST_CASES as DEVELOPMENT_CASES,
    is_responsibility_query as regex_router,
)

from tests.test_query_router_holdout_evaluation import (
    TEST_CASES as HOLDOUT_CASES,
)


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


def print_errors(title, cases, predictions):
    print(f"\n{title}")
    print("-" * 85)

    errors = 0

    for case, prediction in zip(cases, predictions):
        if prediction != case["expected"]:
            errors += 1

            expected = (
                "RESPONSIBILITY"
                if case["expected"]
                else "NOT RESPONSIBILITY"
            )

            predicted = (
                "RESPONSIBILITY"
                if prediction
                else "NOT RESPONSIBILITY"
            )

            print(f"\nQuery: {case['query']}")
            print(f"Expected:  {expected}")
            print(f"Predicted: {predicted}")

    if errors == 0:
        print("No classification errors.")

    print(f"\nTotal errors: {errors}/{len(cases)}")


def main():
    print("=" * 80)
    print("TF-IDF + LOGISTIC REGRESSION QUERY ROUTER")
    print("=" * 80)

    development = normalize_cases(
        DEVELOPMENT_CASES, "Development dataset"
    )

    holdout = normalize_cases(
        HOLDOUT_CASES, "Holdout dataset"
    )

    print(f"\nDevelopment examples: {len(development)}")
    print(f"Holdout examples:     {len(holdout)}")

    x_train = [item["query"] for item in development]
    y_train = [item["expected"] for item in development]

    x_test = [item["query"] for item in holdout]
    y_test = [item["expected"] for item in holdout]

    # Combine word-level and character-level text features.
    feature_extractor = FeatureUnion([
        (
            "word_features",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                sublinear_tf=True,
                strip_accents="unicode",
            ),
        ),
        (
            "character_features",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
            ),
        ),
    ])

    classifier = Pipeline([
        ("features", feature_extractor),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    print("\nTraining classifier on development examples...")
    classifier.fit(x_train, y_train)
    print("Training completed.")

    # Development performance is diagnostic, not an independent result.
    development_predictions = classifier.predict(x_train).tolist()

    development_metrics = calculate_metrics(
        y_train,
        development_predictions,
    )

    print_metrics(
        "TF-IDF CLASSIFIER - DEVELOPMENT",
        development_metrics,
    )

    # Holdout examples are not used during training.
    print("\nEvaluating holdout examples...")

    holdout_predictions = classifier.predict(x_test).tolist()

    holdout_metrics = calculate_metrics(
        y_test,
        holdout_predictions,
    )

    print_metrics(
        "TF-IDF CLASSIFIER - HOLDOUT",
        holdout_metrics,
    )

    # Compare with the existing regex classifier.
    regex_predictions = [
        bool(regex_router(query))
        for query in x_test
    ]

    regex_metrics = calculate_metrics(
        y_test,
        regex_predictions,
    )

    print_metrics(
        "REGEX CLASSIFIER - HOLDOUT",
        regex_metrics,
    )

    print("\nHOLDOUT COMPARISON")
    print("=" * 65)
    print(f"{'Metric':<15}{'TF-IDF':>15}{'Regex':>15}")
    print("-" * 45)

    for metric in ("Accuracy", "Precision", "Recall", "F1"):
        print(
            f"{metric:<15}"
            f"{holdout_metrics[metric]:>15.4f}"
            f"{regex_metrics[metric]:>15.4f}"
        )

    print_errors(
        "TF-IDF CLASSIFIER - HOLDOUT ERRORS",
        holdout,
        holdout_predictions,
    )

    print_errors(
        "REGEX CLASSIFIER - HOLDOUT ERRORS",
        holdout,
        regex_predictions,
    )

    print("\nEXPERIMENT COMPLETED")
    print("No production files were modified.")


if __name__ == "__main__":
    main()
