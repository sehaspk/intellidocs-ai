
import json

import ollama

from rag.retriever import search_documents


QUESTION = ("What network security controls does AWS provide?"
)

DOCUMENT_ID = "case_study_diya"
TOP_K = 5
MODEL = "qwen2.5:1.5b"


def main():

    print("\nSINGLE-STAGE CLAIM AND CITATION EXPERIMENT")
    print("=" * 80)

    # Step 1: Retrieve evidence
    print("\nRetrieving relevant document evidence...")

    results = search_documents(
        QUESTION,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []

    if not documents:
        print("No evidence was retrieved.")
        return

    # Step 2: Assign evidence IDs
    evidence = {}

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        )

        metadata = metadata or {}

        evidence_id = f"E{index + 1}"

        evidence[evidence_id] = {
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page", "Unknown"),
            "document_id": metadata.get(
                "document_id",
                "Unknown"
            ),
            "text": document
        }

    # Step 3: Build evidence context
    context_parts = []

    for evidence_id, item in evidence.items():

        context_parts.append(
            f"""
[{evidence_id}]
Source: {item["source"]}
Page: {item["page"]}
Document ID: {item["document_id"]}

{item["text"]}
"""
        )

    context = "\n\n".join(context_parts)

    print(f"Retrieved evidence passages: {len(evidence)}")

    # Step 4: Generate claims with citations
    prompt = f"""
You are IntelliDocs AI, a document question-answering assistant.

TASK:

Answer the question by extracting the individual security
responsibilities explicitly assigned to AWS customers.

QUESTION:

{QUESTION}

STRICT REQUIREMENTS:

1. Extract every individual customer responsibility explicitly
   listed in the evidence.
2. Create one separate claim for each responsibility.
3. Do not combine multiple responsibilities into one claim.
4. Do not include responsibilities assigned to AWS.
5. Do not invent responsibilities using outside knowledge.
6. Use the evidence passage that directly and explicitly supports
   each claim.
7. Prefer direct evidence over general introductory passages.
8. Select only the smallest number of evidence passages needed
   to directly support each claim.
9. Prefer one directly supporting passage over several loosely
   related passages.
10. Do not cite a passage merely because it mentions AWS,
    security, or networking.
11. If E1 alone directly supports the claim, select only E1.
12. Never select all evidence passages by default.

REQUIRED JSON STRUCTURE:

{{
    "claims": [
        {{
            "text": "One individual customer responsibility.",
            "evidence_ids": ["E1"]
        }}
    ]
}}

DOCUMENT EVIDENCE:

{context}

Return the JSON now.
"""

    print("\nGenerating claims and citations using Ollama...")

    try:
        response = ollama.chat(
            model=MODEL,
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

        raw_output = response["message"]["content"].strip()

    except Exception as error:
        print("\nOllama generation failed:")
        print(error)
        return

    # Step 5: Parse JSON
    try:
        parsed_output = json.loads(raw_output)

    except json.JSONDecodeError:
        print("\nThe model did not return valid JSON.")
        print("\nRaw model output:")
        print(raw_output)
        return

    claims = parsed_output.get("claims", [])

    if not isinstance(claims, list):
        print("\nInvalid JSON structure: 'claims' must be a list.")
        return

    # Step 6: Validate claims and evidence IDs
    valid_claim_count = 0
    invalid_claim_count = 0

    print("\n" + "=" * 80)
    print("GENERATED CLAIMS AND EVIDENCE")
    print("=" * 80)

    for index, claim in enumerate(claims, start=1):

        if not isinstance(claim, dict):
            invalid_claim_count += 1
            print(f"\nClaim {index}: Invalid claim structure.")
            continue

        claim_text = claim.get("text", "")
        evidence_ids = claim.get("evidence_ids", [])

        if not isinstance(claim_text, str) or not claim_text.strip():
            invalid_claim_count += 1
            print(f"\nClaim {index}: Missing claim text.")
            continue

        if not isinstance(evidence_ids, list):
            invalid_claim_count += 1
            print(f"\nClaim {index}: Invalid evidence ID structure.")
            continue

        valid_ids = [
            evidence_id
            for evidence_id in evidence_ids
            if isinstance(evidence_id, str)
            and evidence_id in evidence
        ]

        invalid_ids = [
            evidence_id
            for evidence_id in evidence_ids
            if evidence_id not in valid_ids
        ]

        print(f"\nCLAIM {index}")
        print("-" * 80)
        print(claim_text)

        print("\nSelected evidence:")

        if valid_ids:
            for evidence_id in valid_ids:

                item = evidence[evidence_id]

                print(
                    f"- {evidence_id} | "
                    f"Page {item['page']} | "
                    f"{item['source']}"
                )

            valid_claim_count += 1

        else:
            print("No valid supporting evidence selected.")
            invalid_claim_count += 1

        if invalid_ids:
            print("\nInvalid evidence IDs:", invalid_ids)

    # Step 7: Experiment summary
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY")
    print("=" * 80)

    print(f"Question: {QUESTION}")
    print(f"Retrieved evidence: {len(evidence)}")
    print(f"Generated claims: {len(claims)}")
    print(f"Claims with valid evidence IDs: {valid_claim_count}")
    print(f"Claims without valid evidence: {invalid_claim_count}")

    print("\nIMPORTANT:")
    print(
        "Valid evidence IDs confirm that citations refer to "
        "retrieved passages. They do not prove that the passages "
        "actually support the claims."
    )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
