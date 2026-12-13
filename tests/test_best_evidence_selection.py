
import json
import ollama

from rag.retriever import search_documents


QUESTION = "What network security controls does AWS provide?"

CLAIM = (
    "AWS Security Groups support both inbound and outbound "
    "traffic rules that explicitly allow and deny connections."
)

DOCUMENT_ID = "case_study_diya"
TOP_K = 5
MODEL = "qwen2.5:1.5b"


def main():

    print("\nBEST EVIDENCE VALIDATION EXPERIMENT")
    print("=" * 80)

    # Step 1: Retrieve evidence
    print("\nRetrieving document evidence...")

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
        print("No evidence retrieved.")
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

{item["text"]}
"""
        )

    context = "\n\n".join(context_parts)

    print(f"Retrieved evidence passages: {len(evidence)}")

    print("\nCLAIM TO VALIDATE:")
    print(CLAIM)

    # Step 4: Build validation prompt
    prompt = f"""
You are an evidence-based claim validation system.

Your task is to determine whether the provided document evidence
supports the entire claim.

CLAIM:

{CLAIM}

DOCUMENT EVIDENCE:

{context}

STRICT RULES:

1. Determine whether the evidence directly supports the entire claim.
2. Return "supported" only when the evidence directly establishes
   every important part of the claim.
3. Return "partially_supported" when evidence establishes only
   some parts of the claim.
4. Return "unsupported" when no evidence establishes the claim.
5. Do not use general topic similarity as proof.
6. Do not infer technical capabilities that are not explicitly stated.
7. If unsupported, set best_evidence_id to null.
8. Use only the evidence IDs provided.
9. Return valid JSON only.
10. Do not include Markdown or explanations outside the JSON.

REQUIRED JSON FORMAT:

{{
    "status": "supported",
    "best_evidence_id": "E1",
    "reason": "Brief explanation."
}}
"""

    # Step 5: Generate validation result
    print("\nAsking Ollama to validate the claim...")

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

        print("\nOllama error:")
        print(error)
        return

    # Step 6: Parse JSON
    try:

        result = json.loads(raw_output)

    except json.JSONDecodeError:

        print("\nInvalid JSON returned by the model:")
        print(raw_output)
        return

    status = result.get("status")
    selected_id = result.get("best_evidence_id")
    reason = result.get("reason", "")

    allowed_statuses = {
        "supported",
        "partially_supported",
        "unsupported"
    }

    if status not in allowed_statuses:

        print("\nInvalid validation status:")
        print(status)
        return

    # Step 7: Validate evidence ID
    if status == "unsupported":

        if selected_id is not None:

            print("\nWARNING: Unsupported claim must not have an evidence ID.")
            print(f"Model returned: {selected_id}")
            return

    elif selected_id not in evidence:

        print("\nWARNING: Invalid evidence ID.")
        print(f"Model returned: {selected_id}")
        return

    # Step 8: Display result
    print("\n" + "=" * 80)
    print("CLAIM VALIDATION RESULT")
    print("=" * 80)

    print(f"\nStatus: {status.upper()}")
    print(f"Selected evidence: {selected_id}")
    print(f"Reason: {reason}")

    if selected_id is not None:

        selected = evidence[selected_id]

        print("\nSELECTED PASSAGE")
        print("-" * 80)
        print(f"Source: {selected['source']}")
        print(f"Page: {selected['page']}")
        print("\nEvidence text:")
        print(selected["text"])

    # Step 9: Summary
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY")
    print("=" * 80)

    print(f"Question: {QUESTION}")
    print(f"Retrieved passages: {len(evidence)}")
    print(f"Claim status: {status}")
    print(f"Selected evidence: {selected_id}")

    print("\nIMPORTANT:")
    print(
        "JSON and evidence ID validation do not prove factual correctness. "
        "The selected evidence and validation decision still require "
        "independent review."
    )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
