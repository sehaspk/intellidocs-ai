
import json
import ollama

from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import (
    extract_structured_units
)


DOCUMENT_ID = "case_study_diya"
MODEL_NAME = "qwen2.5:1.5b"

TEST_CASES = [
    {
        "query": "Who protects AWS account credentials and identities?",
        "expected": ["C1"]
    },
    {
        "query": "Who configures IAM permissions?",
        "expected": ["C2"]
    },
    {
        "query": "Who secures operating systems and applications?",
        "expected": ["C3"]
    },
    {
        "query": "Who protects application data?",
        "expected": ["C4"]
    },
    {
        "query": "Who configures AWS network controls?",
        "expected": ["C5"]
    },
    {
        "query": "Who enables suitable encryption?",
        "expected": ["C6"]
    },
    {
        "query": "Who monitors activity and responds to security events?",
        "expected": ["C7"]
    },
    {
        "query": "What are all the responsibilities of AWS customers?",
        "expected": [
            "C1", "C2", "C3", "C4", "C5", "C6", "C7"
        ]
    }
]


def retrieve_responsibility_evidence():

    results = search_documents(
        "What are the responsibilities of AWS customers?",
        n_results=5,
        document_id=DOCUMENT_ID
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []

    evidence = []
    seen = set()

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        units = extract_structured_units(
            text=document,
            page=metadata.get("page", 0),
            source=metadata.get("source", "Unknown document"),
            document_id=metadata.get("document_id", DOCUMENT_ID)
        )

        for unit in units:

            if unit.get("section_type") != (
                "CUSTOMER RESPONSIBILITIES"
            ):
                continue

            claim = unit.get("evidence", "").strip()
            normalized = " ".join(claim.lower().split())

            if claim and normalized not in seen:

                seen.add(normalized)

                evidence.append({
                    "id": f"C{len(evidence) + 1}",
                    "claim": claim,
                    "source": unit.get("source"),
                    "page": unit.get("page")
                })

    return evidence


def select_evidence(query, evidence):

    evidence_text = "\n".join(
        f"{item['id']}: {item['claim']}"
        for item in evidence
    )

    prompt = f"""
You are an evidence selection system.

Select only the evidence items that directly answer the question.

Rules:
1. Use only the supplied evidence.
2. Select every item directly relevant to the question.
3. Do not select unrelated items.
4. For a question asking for all customer responsibilities,
   select all seven items.
5. Return valid JSON only.
6. Do not explain your selection.

Question:
{query}

Evidence:
{evidence_text}

Required JSON format:
{{
    "selected_ids": ["C1", "C2"]
}}
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        format="json",
        options={
            "temperature": 0
        }
    )

    raw = response["message"]["content"]

    parsed = json.loads(raw)

    selected = parsed.get("selected_ids", [])

    if not isinstance(selected, list):
        return [], raw

    valid_ids = {
        item["id"]
        for item in evidence
    }

    selected = [
        item
        for item in selected
        if isinstance(item, str) and item in valid_ids
    ]

    return list(dict.fromkeys(selected)), raw


def main():

    print("=" * 85)
    print("RESPONSIBILITY EVIDENCE SELECTION EXPERIMENT")
    print("=" * 85)

    print("\nExtracting responsibility evidence...")

    evidence = retrieve_responsibility_evidence()

    print(f"Available evidence items: {len(evidence)}")

    if len(evidence) != 7:
        print("FAIL: Expected exactly seven evidence items.")
        return

    for item in evidence:
        print(f"{item['id']}: {item['claim']}")

    passed = 0
    total = len(TEST_CASES)

    print("\n" + "=" * 85)
    print("QUESTION-TO-EVIDENCE SELECTION")
    print("=" * 85)

    for index, test in enumerate(TEST_CASES, start=1):

        query = test["query"]
        expected = set(test["expected"])

        print(f"\nTEST {index}: {query}")

        try:

            selected, raw = select_evidence(
                query,
                evidence
            )

            selected_set = set(selected)

            print(f"Expected IDs: {sorted(expected)}")
            print(f"Selected IDs: {sorted(selected_set)}")

            if selected_set == expected:
                passed += 1
                print("Result: PASS")
            else:
                print("Result: FAIL")

        except Exception as error:

            print(f"Result: ERROR - {error}")

    print("\n" + "=" * 85)
    print("FINAL RESULTS")
    print("=" * 85)

    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Exact selection accuracy: {passed / total * 100:.2f}%")

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
