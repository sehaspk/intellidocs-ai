
import numpy as np

from rag.embedding_generator import generate_embeddings
from tests.test_responsibility_evidence_selection import (
    retrieve_responsibility_evidence
)


THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60]

TEST_CASES = [
    # Relevant questions
    {"query": "How should AWS login credentials and user identities be protected?", "expected": "C1"},
    {"query": "Which party sets access permissions through IAM?", "expected": "C2"},
    {"query": "Who maintains the security of operating systems and applications?", "expected": "C3"},
    {"query": "Who safeguards information stored in applications?", "expected": "C4"},
    {"query": "Who sets up network security rules and controls?", "expected": "C5"},
    {"query": "Who is responsible for enabling data encryption?", "expected": "C6"},
    {"query": "Who tracks cloud activity and handles security incidents?", "expected": "C7"},

    # Easy negative questions
    {"query": "What is the AWS pricing model?", "expected": None},
    {"query": "Which AWS regions are available?", "expected": None},
    {"query": "What is the difference between EC2 and S3?", "expected": None},
    {"query": "What are ISO 27001 and SOC 2?", "expected": None},
    {"query": "How does AWS calculate monthly service costs?", "expected": None},

    # Hard negative questions
    {"query": "What is IAM and how does it work?", "expected": None},
    {"query": "Explain encryption at rest in cloud computing.", "expected": None},
    {"query": "How does AWS CloudTrail work?", "expected": None},
    {"query": "Who secures AWS physical data centers?", "expected": None},
    {"query": "Who manages the underlying AWS cloud infrastructure?", "expected": None},
    {"query": "What is the purpose of network security controls?", "expected": None},
    {"query": "Explain the difference between security groups and network ACLs.", "expected": None},
    {"query": "What is the purpose of multi-factor authentication?", "expected": None}
]


def cosine_similarity(a, b):

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def main():

    print("=" * 85)
    print("EMBEDDING THRESHOLD AND HARD-NEGATIVE EVALUATION")
    print("=" * 85)

    evidence = retrieve_responsibility_evidence()

    if len(evidence) != 7:
        print("FAIL: Expected seven responsibility bullets.")
        return

    evidence_texts = [
        item["claim"]
        for item in evidence
    ]

    evidence_embeddings = generate_embeddings(
        evidence_texts
    )

    results = []

    print("\nCalculating question similarity scores...")

    for index, test in enumerate(TEST_CASES, start=1):

        query_embedding = generate_embeddings(
            [test["query"]]
        )[0]

        scores = []

        for item, embedding in zip(
            evidence,
            evidence_embeddings
        ):

            score = cosine_similarity(
                query_embedding,
                embedding
            )

            scores.append({
                "id": item["id"],
                "score": score
            })

        scores.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        results.append({
            "query": test["query"],
            "expected": test["expected"],
            "top_id": scores[0]["id"],
            "top_score": scores[0]["score"]
        })

        print(f"\nTEST {index}: {test['query']}")
        print(f"Expected: {test['expected']}")
        print(f"Top match: {scores[0]['id']}")
        print(f"Top similarity: {scores[0]['score']:.4f}")

    print("\n" + "=" * 85)
    print("THRESHOLD COMPARISON")
    print("=" * 85)

    positives = [
        item for item in results
        if item["expected"] is not None
    ]

    negatives = [
        item for item in results
        if item["expected"] is None
    ]

    print(
        f"\nPositive questions: {len(positives)}"
        f"\nNegative questions: {len(negatives)}"
    )

    print(
        "\nThreshold | Correct positive | "
        "Missed positive | False positive | Correct rejection"
    )

    for threshold in THRESHOLDS:

        correct_positive = 0
        missed_positive = 0
        false_positive = 0
        correct_rejection = 0

        for item in positives:

            accepted = item["top_score"] >= threshold

            correct = (
                accepted
                and item["top_id"] == item["expected"]
            )

            if correct:
                correct_positive += 1
            else:
                missed_positive += 1

        for item in negatives:

            accepted = item["top_score"] >= threshold

            if accepted:
                false_positive += 1
            else:
                correct_rejection += 1

        print(
            f"{threshold:9.2f} | "
            f"{correct_positive:16} | "
            f"{missed_positive:15} | "
            f"{false_positive:14} | "
            f"{correct_rejection:17}"
        )

    print("\n" + "=" * 85)
    print("EXPERIMENT COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
