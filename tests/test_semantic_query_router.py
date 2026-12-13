
import numpy as np
from sentence_transformers import SentenceTransformer

from tests.test_query_router_robustness_v3 import (
    TEST_CASES as DEVELOPMENT_CASES,
    is_responsibility_query as regex_router,
)
from tests.test_query_router_holdout_evaluation import (
    TEST_CASES as HOLDOUT_CASES,
)


MODEL_NAME = "all-MiniLM-L6-v2"
TOP_PROTOTYPES = 3
MINIMUM_DEVELOPMENT_PRECISION = 0.90

# These are semantic reference examples, not copies of the evaluation queries.
POSITIVE_PROTOTYPES = [
    "What security responsibilities belong to the AWS customer rather than AWS?",
    "What security tasks must the cloud account owner perform?",
    "Which cloud security controls must an organization configure and maintain?",
    "What does the customer need to secure, protect, monitor, or manage in the cloud?",
    "Who is accountable for securing customer-deployed applications and data?",
    "What obligations remain with the tenant or service consumer under shared responsibility?",
    "Which tasks are on our side of the cloud provider and customer security boundary?",
    "Who must configure IAM, patch guest operating systems, protect data, and monitor security events?",
    "What security duties must the organization using a cloud platform carry out?",
    "Which parts of a cloud environment must the customer manage themselves?",
]

NEGATIVE_PROTOTYPES = [
    "What security measures does AWS provide and operate for its cloud infrastructure?",
    "How do I configure or use an AWS service such as IAM, MFA, S3, or CloudTrail?",
    "What features, pricing, availability, or technical behavior does an AWS service provide?",
    "Who maintains AWS physical data centers and underlying hardware?",
    "How does AWS protect its own cloud platform and infrastructure?",
    "What is the definition of the AWS Shared Responsibility Model?",
    "How do customers sign up, contact support, or use the AWS console?",
    "What services and security features are available from a cloud provider?",
    "How does a particular AWS service work?",
    "What responsibilities does the cloud provider have for its infrastructure?",
]


def normalize_label(value):
    """Convert common test-label formats into True or False."""
    if isinstance(value, bool):
        return value

    if isinstance(value, (int, np.integer)):
        return bool(value)

    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")

    positive_labels = {
        "true", "yes", "1", "positive", "responsibility",
        "customer_responsibility", "customer", "responsibility_query",
    }

    negative_labels = {
        "false", "no", "0", "negative", "non_responsibility",
        "not_responsibility", "general", "non_responsibility_query",
    }

    if text in positive_labels:
        return True

    if text in negative_labels:
        return False

    raise ValueError(f"Unrecognized test label: {value!r}")


def normalize_cases(cases, dataset_name):
    """Support dictionary, tuple, and query-to-label test-case formats."""
    normalized = []

    if isinstance(cases, dict):
        if "query" in cases or "text" in cases:
            cases = [cases]
        else:
            cases = list(cases.items())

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
                    "could not identify query and expected label."
                )

        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            first, second = item[0], item[1]

            if isinstance(first, bool):
                label, query = first, second
            else:
                query, label = first, second

        else:
            raise ValueError(
                f"{dataset_name}, case {index}: unsupported format: {item!r}"
            )

        normalized.append({
            "query": str(query),
            "expected": normalize_label(label),
        })

    if not normalized:
        raise ValueError(f"{dataset_name} contains no test cases.")

    return normalized


def calculate_metrics(actual, predicted):
    tp = sum(a and p for a, p in zip(actual, predicted))
    fp = sum((not a) and p for a, p in zip(actual, predicted))
    tn = sum((not a) and (not p) for a, p in zip(actual, predicted))
    fn = sum(a and (not p) for a, p in zip(actual, predicted))

    accuracy = (tp + tn) / len(actual) if actual else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0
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
    print("-" * 65)
    print(f"TP:        {metrics['TP']}")
    print(f"FP:        {metrics['FP']}")
    print(f"TN:        {metrics['TN']}")
    print(f"FN:        {metrics['FN']}")
    print(f"Accuracy:  {metrics['Accuracy']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Recall:    {metrics['Recall']:.4f}")
    print(f"F1:        {metrics['F1']:.4f}")


def top_k_average(scores, k):
    """Average the highest k prototype similarities."""
    k = min(k, len(scores))
    return float(np.mean(np.sort(scores)[-k:]))


def build_semantic_scores(model, cases, positive_vectors, negative_vectors):
    queries = [case["query"] for case in cases]

    query_vectors = model.encode(
        queries,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    positive_scores = query_vectors @ positive_vectors.T
    negative_scores = query_vectors @ negative_vectors.T

    results = []

    for index, case in enumerate(cases):
        positive_score = top_k_average(
            positive_scores[index], TOP_PROTOTYPES
        )

        negative_score = top_k_average(
            negative_scores[index], TOP_PROTOTYPES
        )

        results.append({
            "query": case["query"],
            "expected": case["expected"],
            "positive_score": positive_score,
            "negative_score": negative_score,
            "margin": positive_score - negative_score,
        })

    return results


def choose_threshold(development_results):
    """
    Select the threshold using development data only.
    Prefer thresholds with at least 90% precision.
    """
    margins = sorted(set(item["margin"] for item in development_results))

    candidates = [-1.0]
    candidates.extend(margins)
    candidates.append(1.0)

    actual = [item["expected"] for item in development_results]

    valid_options = []
    all_options = []

    for threshold in candidates:
        predicted = [
            item["margin"] >= threshold
            for item in development_results
        ]

        metrics = calculate_metrics(actual, predicted)

        option = {
            "threshold": threshold,
            "metrics": metrics,
        }

        all_options.append(option)

        if metrics["Precision"] >= MINIMUM_DEVELOPMENT_PRECISION:
            valid_options.append(option)

    options = valid_options if valid_options else all_options

    # Highest F1 first, then recall, then the more conservative threshold.
    best = max(
        options,
        key=lambda item: (
            item["metrics"]["F1"],
            item["metrics"]["Recall"],
            item["threshold"],
        ),
    )

    return best["threshold"], best["metrics"], bool(valid_options)


def evaluate_semantic_router(results, threshold):
    actual = [item["expected"] for item in results]

    predicted = [
        item["margin"] >= threshold
        for item in results
    ]

    return calculate_metrics(actual, predicted), predicted


def evaluate_regex_router(cases):
    actual = [case["expected"] for case in cases]
    predicted = [
        bool(regex_router(case["query"]))
        for case in cases
    ]

    return calculate_metrics(actual, predicted), predicted


def print_misclassifications(results, predictions, title):
    print(f"\n{title}")
    print("-" * 90)

    found = False

    for item, prediction in zip(results, predictions):
        if prediction != item["expected"]:
            found = True

            expected_label = (
                "RESPONSIBILITY" if item["expected"] else "NOT RESPONSIBILITY"
            )

            predicted_label = (
                "RESPONSIBILITY" if prediction else "NOT RESPONSIBILITY"
            )

            print(f"\nQuery: {item['query']}")
            print(f"Expected:  {expected_label}")
            print(f"Predicted: {predicted_label}")

            if "margin" in item:
                print(f"Margin: {item['margin']:.4f}")

    if not found:
        print("No misclassifications.")


def main():
    print("=" * 80)
    print("SEMANTIC QUERY ROUTER EXPERIMENT")
    print("=" * 80)

    development_cases = normalize_cases(
        DEVELOPMENT_CASES, "Development dataset"
    )

    holdout_cases = normalize_cases(
        HOLDOUT_CASES, "Holdout dataset"
    )

    print(f"\nDevelopment queries: {len(development_cases)}")
    print(f"Holdout queries:     {len(holdout_cases)}")
    print(f"Positive prototypes: {len(POSITIVE_PROTOTYPES)}")
    print(f"Negative prototypes: {len(NEGATIVE_PROTOTYPES)}")

    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME)
    print("Model loaded.")

    print("\nEncoding semantic prototypes...")

    positive_vectors = model.encode(
        POSITIVE_PROTOTYPES,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    negative_vectors = model.encode(
        NEGATIVE_PROTOTYPES,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    print("Prototypes encoded.")

    print("\nEvaluating development dataset...")

    development_results = build_semantic_scores(
        model,
        development_cases,
        positive_vectors,
        negative_vectors,
    )

    threshold, development_metrics, precision_constraint_met = (
        choose_threshold(development_results)
    )

    print(f"\nSelected semantic threshold: {threshold:.4f}")
    print(
        "Development precision constraint met:",
        precision_constraint_met,
    )

    print_metrics(
        "SEMANTIC ROUTER - DEVELOPMENT",
        development_metrics,
    )

    print("\nEvaluating untouched holdout dataset...")

    holdout_results = build_semantic_scores(
        model,
        holdout_cases,
        positive_vectors,
        negative_vectors,
    )

    semantic_metrics, semantic_predictions = evaluate_semantic_router(
        holdout_results,
        threshold,
    )

    regex_metrics, regex_predictions = evaluate_regex_router(
        holdout_cases
    )

    print_metrics(
        "SEMANTIC ROUTER - HOLDOUT",
        semantic_metrics,
    )

    print_metrics(
        "REGEX ROUTER - HOLDOUT",
        regex_metrics,
    )

    print("\nHOLDOUT COMPARISON")
    print("=" * 80)
    print(
        f"{'Metric':<15}"
        f"{'Semantic':>15}"
        f"{'Regex':>15}"
    )
    print("-" * 45)

    for metric in ("Accuracy", "Precision", "Recall", "F1"):
        print(
            f"{metric:<15}"
            f"{semantic_metrics[metric]:>15.4f}"
            f"{regex_metrics[metric]:>15.4f}"
        )

    print_misclassifications(
        holdout_results,
        semantic_predictions,
        "SEMANTIC ROUTER - HOLDOUT ERRORS",
    )

    print_misclassifications(
        holdout_results,
        regex_predictions,
        "REGEX ROUTER - HOLDOUT ERRORS",
    )

    print("\nSEMANTIC SCORE EXAMPLES")
    print("=" * 80)

    for item, prediction in list(
        zip(holdout_results, semantic_predictions)
    )[:10]:
        print(f"\nQuery: {item['query']}")
        print(f"Positive similarity: {item['positive_score']:.4f}")
        print(f"Negative similarity: {item['negative_score']:.4f}")
        print(f"Margin:              {item['margin']:.4f}")
        print(
            "Prediction:",
            "RESPONSIBILITY" if prediction else "NOT RESPONSIBILITY",
        )

    print("\nEXPERIMENT COMPLETED")
    print("Production retrieval code was not modified.")


if __name__ == "__main__":
    main()
