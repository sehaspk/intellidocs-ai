
import numpy as np

from rag.embedding_generator import generate_embeddings
from rag.responsibility_scope import classify_scope

from tests.test_responsibility_evidence_selection import (
    retrieve_responsibility_evidence
)


THRESHOLD = 0.55

TEST_CASES = [
    # Relevant questions
    {"query": "How should AWS login credentials and user identities be protected?", "expected": "C1"},
    {"query": "Which party sets access permissions through IAM?", "expected": "C2"},
    {"query": "Who maintains the security of operating systems and applications?", "expected": "C3"},
    {"query": "Who safeguards information stored in applications?", "expected": "C4"},
    {"query": "Who sets up network security rules and controls?", "expected": "C5"},
    {"query": "Who is responsible for enabling data encryption?", "expected": "C6"},
    {"query": "Who tracks cloud activity and handles security incidents?", "expected": "C7"},

    # Unrelated and difficult negative questions
    {"query": "What is the AWS pricing model?", "expected": None},
    {"query": "Which AWS regions are available?", "expected": None},
    {"query": "What is the difference between EC2 and S3?", "expected": None},
    {"query": "What are ISO 27001 and SOC 2?", "expected": None},
    {"query": "How does AWS calculate monthly service costs?", "expected": None},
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
    print("HYBRID RESPONSIBILITY MATCHING EXPERIMENT")
    print("=" * 85)

    evidence = retrieve_responsibility_evidence()

    if len(evidence) != 7:
        print("FAIL: Expected seven evidence items.")
        return

    evidence_embeddings = generate_embeddings(
        [item["claim"] for item in evidence]
    )

    correct_positive = 0
    missed_positive = 0
    false_positive = 0
    correct_rejection = 0

    print(f"\nSimilarity threshold: {THRESHOLD}")
    print("\n" + "=" * 85)
    print("TEST RESULTS")
    print("=" * 85)

    for index, test in enumerate(TEST_CASES, start=1):

        query = test["query"]
        expected = test["expected"]

        scope = classify_scope(query)

        query_embedding = generate_embeddings([query])[0]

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

        top_id = scores[0]["id"]
        top_score = scores[0]["score"]

        accepted = (
            scope == "CUSTOMER_RESPONSIBILITIES"
            and top_score >= THRESHOLD
        )

        if expected is not None:

            if accepted and top_id == expected:
                correct_positive += 1
                result = "PASS"
            else:
                missed_positive += 1
                result = "FAIL"

        else:

            if accepted:
                false_positive += 1
                result = "FALSE ACCEPT"
            else:
                correct_rejection += 1
                result = "PASS"

        print(f"\nTEST {index}: {query}")
        print(f"Expected: {expected}")
        print(f"Scope: {scope}")
        print(f"Top match: {top_id}")
        print(f"Similarity: {top_score:.4f}")
        print(f"Accepted: {accepted}")
        print(f"Result: {result}")

    positive_total = sum(
        1 for item in TEST_CASES
        if item["expected"] is not None
    )

    negative_total = len(TEST_CASES) - positive_total

    print("\n" + "=" * 85)
    print("FINAL RESULTS")
    print("=" * 85)

    print(f"Relevant questions: {positive_total}")
    print(f"Correctly matched: {correct_positive}")
    print(f"Missed relevant: {missed_positive}")

    print(f"\nUnrelated questions: {negative_total}")
    print(f"Correctly rejected: {correct_rejection}")
    print(f"False acceptances: {false_positive}")

    print(
        f"\nRelevant acceptance rate: "
        f"{correct_positive / positive_total * 100:.2f}%"
    )

    print(
        f"Unrelated rejection rate: "
        f"{correct_rejection / negative_total * 100:.2f}%"
    )

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
