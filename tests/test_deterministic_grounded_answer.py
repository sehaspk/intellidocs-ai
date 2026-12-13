
import re

import numpy as np

from rag.retriever import search_documents
from rag.embedding_generator import generate_embeddings
from rag.responsibility_scope import classify_scope

from tests.test_structured_evidence_extraction import (
    extract_structured_units
)


DOCUMENT_ID = "case_study_diya"
TOP_K = 5
SIMILARITY_THRESHOLD = 0.55

NOT_FOUND_MESSAGE = (
    "The information was not found in the uploaded documents."
)


POSITIVE_CASES = [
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


BROAD_CASE = {
    "query": "What are all the responsibilities of AWS customers?",
    "expected": [
        "C1", "C2", "C3", "C4", "C5", "C6", "C7"
    ]
}


NEGATIVE_CASES = [
    "What is the AWS pricing model?",
    "Which AWS regions are available?",
    "What is the difference between EC2 and S3?",
    "What are ISO 27001 and SOC 2?",
    "How does AWS calculate monthly service costs?",
    "What is IAM and how does it work?",
    "Explain encryption at rest in cloud computing.",
    "How does AWS CloudTrail work?",
    "Who secures AWS physical data centers?",
    "Who manages the underlying AWS cloud infrastructure?",
    "What is the purpose of network security controls?",
    "Explain the difference between security groups and network ACLs.",
    "What is the purpose of multi-factor authentication?"
]


def cosine_similarity(a, b):

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


def retrieve_evidence():

    print("Retrieving responsibility evidence...")

    results = search_documents(
        "What are the responsibilities of AWS customers?",
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []

    if not documents:
        return []

    evidence = []
    seen = set()

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        page = metadata.get("page", 0)

        source = metadata.get(
            "source",
            "Unknown document"
        )

        document_id = metadata.get(
            "document_id",
            DOCUMENT_ID
        )

        units = extract_structured_units(
            text=document,
            page=page,
            source=source,
            document_id=document_id
        )

        for unit in units:

            if unit.get("section_type") != (
                "CUSTOMER RESPONSIBILITIES"
            ):
                continue

            claim = unit.get("evidence", "").strip()

            if not claim:
                continue

            normalized = " ".join(
                claim.lower().split()
            )

            if normalized in seen:
                continue

            seen.add(normalized)

            evidence.append({
                "id": f"C{len(evidence) + 1}",
                "claim": claim,
                "source": unit.get("source", source),
                "page": unit.get("page", page),
                "document_id": unit.get(
                    "document_id",
                    document_id
                )
            })

    return evidence


def is_broad_responsibility_query(query):

    text = query.lower()

    asks_for_all = bool(
        re.search(
            r"\b(all|every|list|enumerate)\b",
            text
        )
    )

    mentions_responsibilities = bool(
        re.search(
            r"\bresponsibilit(?:y|ies)\b",
            text
        )
    )

    return asks_for_all and mentions_responsibilities


def match_evidence(query, evidence, evidence_embeddings):

    scope = classify_scope(query)

    if scope != "CUSTOMER_RESPONSIBILITIES":
        return {
            "accepted": False,
            "reason": f"Scope rejected: {scope}",
            "matches": [],
            "scope": scope
        }

    if is_broad_responsibility_query(query):

        return {
            "accepted": True,
            "reason": "Broad responsibility request",
            "matches": evidence,
            "scope": scope
        }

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
            "evidence": item,
            "similarity": score
        })

    scores.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    if not scores:
        return {
            "accepted": False,
            "reason": "No evidence available",
            "matches": [],
            "scope": scope
        }

    best = scores[0]

    if best["similarity"] < SIMILARITY_THRESHOLD:

        return {
            "accepted": False,
            "reason": "Similarity below threshold",
            "matches": [],
            "scope": scope,
            "similarity": best["similarity"]
        }

    return {
        "accepted": True,
        "reason": "Evidence matched",
        "matches": [best["evidence"]],
        "scope": scope,
        "similarity": best["similarity"]
    }


def generate_grounded_answer(result):

    if not result["accepted"]:
        return NOT_FOUND_MESSAGE

    answer_parts = []

    for index, item in enumerate(
        result["matches"],
        start=1
    ):

        citation = (
            f"[{item['source']}, "
            f"Page {item['page']}]"
        )

        answer_parts.append(
            f"{index}. {item['claim']} {citation}"
        )

    if len(answer_parts) == 1:
        return answer_parts[0]

    return (
        "According to the uploaded document, "
        "the AWS customer responsibilities are:\n"
        + "\n".join(answer_parts)
    )


def main():

    print("=" * 85)
    print("DETERMINISTIC GROUNDED ANSWER EXPERIMENT")
    print("=" * 85)

    evidence = retrieve_evidence()

    print(f"\nExtracted evidence: {len(evidence)}")

    if len(evidence) != 7:

        print(
            "FAIL: Expected seven responsibility statements."
        )

        return

    for item in evidence:

        print(
            f"{item['id']}: {item['claim']} "
            f"(Page {item['page']})"
        )

    print("\nGenerating evidence embeddings...")

    evidence_texts = [
        item["claim"]
        for item in evidence
    ]

    evidence_embeddings = generate_embeddings(
        evidence_texts
    )

    positive_passed = 0
    negative_passed = 0

    print("\n" + "=" * 85)
    print("INDIVIDUAL RESPONSIBILITY QUESTIONS")
    print("=" * 85)

    for index, test in enumerate(
        POSITIVE_CASES,
        start=1
    ):

        result = match_evidence(
            test["query"],
            evidence,
            evidence_embeddings
        )

        selected_ids = [
            item["id"]
            for item in result["matches"]
        ]

        passed = (
            result["accepted"]
            and selected_ids == [test["expected"]]
        )

        if passed:
            positive_passed += 1

        print(f"\nTEST {index}: {test['query']}")
        print(f"Expected: {test['expected']}")
        print(f"Selected: {selected_ids}")
        print(f"Scope: {result['scope']}")

        if "similarity" in result:
            print(
                f"Similarity: {result['similarity']:.4f}"
            )

        print(f"Result: {'PASS' if passed else 'FAIL'}")

        if passed:
            print("Generated answer:")
            print(generate_grounded_answer(result))

    print("\n" + "=" * 85)
    print("BROAD RESPONSIBILITY QUESTION")
    print("=" * 85)

    broad_result = match_evidence(
        BROAD_CASE["query"],
        evidence,
        evidence_embeddings
    )

    broad_ids = [
        item["id"]
        for item in broad_result["matches"]
    ]

    broad_passed = (
        broad_result["accepted"]
        and broad_ids == BROAD_CASE["expected"]
    )

    print(f"Question: {BROAD_CASE['query']}")
    print(f"Expected: {BROAD_CASE['expected']}")
    print(f"Selected: {broad_ids}")
    print(f"Result: {'PASS' if broad_passed else 'FAIL'}")

    if broad_passed:
        print("\nGenerated answer:")
        print(generate_grounded_answer(broad_result))

    print("\n" + "=" * 85)
    print("UNRELATED AND OUT-OF-SCOPE QUESTIONS")
    print("=" * 85)

    for index, query in enumerate(
        NEGATIVE_CASES,
        start=1
    ):

        result = match_evidence(
            query,
            evidence,
            evidence_embeddings
        )

        passed = not result["accepted"]

        if passed:
            negative_passed += 1

        print(f"\nTEST {index}: {query}")
        print(f"Scope: {result['scope']}")
        print(f"Reason: {result['reason']}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

        if not result["accepted"]:
            print(
                f"Answer: {generate_grounded_answer(result)}"
            )

    total_positive = len(POSITIVE_CASES)
    total_negative = len(NEGATIVE_CASES)

    print("\n" + "=" * 85)
    print("FINAL RESULTS")
    print("=" * 85)

    print(
        f"Individual questions: "
        f"{positive_passed}/{total_positive}"
    )

    print(
        f"Broad responsibility question: "
        f"{'PASS' if broad_passed else 'FAIL'}"
    )

    print(
        f"Negative questions rejected: "
        f"{negative_passed}/{total_negative}"
    )

    total_passed = (
        positive_passed
        + int(broad_passed)
        + negative_passed
    )

    total_tests = (
        total_positive
        + 1
        + total_negative
    )

    print(
        f"\nOverall: {total_passed}/{total_tests}"
    )

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
