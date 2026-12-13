
import numpy as np

from rag.embedding_generator import generate_embeddings
from tests.test_responsibility_evidence_selection import (
    retrieve_responsibility_evidence
)


TEST_CASES = [
    {
        "query": "Who protects AWS account credentials and identities?",
        "expected": "C1"
    },
    {
        "query": "Who configures IAM permissions?",
        "expected": "C2"
    },
    {
        "query": "Who secures operating systems and applications?",
        "expected": "C3"
    },
    {
        "query": "Who protects application data?",
        "expected": "C4"
    },
    {
        "query": "Who configures AWS network controls?",
        "expected": "C5"
    },
    {
        "query": "Who enables suitable encryption?",
        "expected": "C6"
    },
    {
        "query": "Who monitors activity and responds to security events?",
        "expected": "C7"
    }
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
    print("EMBEDDING-BASED RESPONSIBILITY MATCHING")
    print("=" * 85)

    evidence = retrieve_responsibility_evidence()

    if len(evidence) != 7:
        print("FAIL: Expected seven responsibility bullets.")
        return

    evidence_texts = [
        item["claim"]
        for item in evidence
    ]

    print("\nGenerating responsibility embeddings...")

    evidence_embeddings = generate_embeddings(
        evidence_texts
    )

    passed = 0

    reciprocal_ranks = []

    print("\n" + "=" * 85)
    print("QUESTION MATCHING RESULTS")
    print("=" * 85)

    for index, test in enumerate(TEST_CASES, start=1):

        query = test["query"]
        expected = test["expected"]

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
                "claim": item["claim"],
                "score": score
            })

        scores.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        ranking = [
            item["id"]
            for item in scores
        ]

        rank = ranking.index(expected) + 1

        reciprocal_ranks.append(1 / rank)

        if rank == 1:
            passed += 1

        print(f"\nTEST {index}: {query}")
        print(f"Expected: {expected}")
        print(f"Top match: {scores[0]['id']}")
        print(f"Expected rank: {rank}")
        print(f"Top similarity: {scores[0]['score']:.4f}")
        print(f"Result: {'PASS' if rank == 1 else 'FAIL'}")

        print("Top three matches:")

        for item in scores[:3]:

            print(
                f"  {item['id']} | "
                f"{item['score']:.4f} | "
                f"{item['claim']}"
            )

    print("\n" + "=" * 85)
    print("FINAL RESULTS")
    print("=" * 85)

    print(f"Total questions: {len(TEST_CASES)}")
    print(f"Correct top-1 matches: {passed}")
    print(
        f"Top-1 accuracy: "
        f"{passed / len(TEST_CASES) * 100:.2f}%"
    )
    print(
        f"Mean Reciprocal Rank: "
        f"{np.mean(reciprocal_ranks):.4f}"
    )

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
