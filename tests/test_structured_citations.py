
import json

import ollama

from rag.retriever import search_documents


QUESTION = "What are the responsibilities of AWS customers?"
DOCUMENT_ID = "case_study_diya"


def main():

    print("\nCLAIM-LEVEL CITATION EXPERIMENT")
    print("=" * 80)

    results = search_documents(
        QUESTION,
        n_results=5,
        document_id=DOCUMENT_ID
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []

    if not documents:
        print("No evidence retrieved.")
        return

    context_parts = []
    valid_ids = []

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        evidence_id = f"E{index + 1}"
        valid_ids.append(evidence_id)

        page = metadata.get("page", "Unknown")

        context_parts.append(
            f"[{evidence_id}] PAGE {page}\n{document}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are an evidence-grounded document question-answering system.

Answer the user's question using ONLY the supplied evidence.

Return valid JSON with this exact structure:

{{
  "claims": [
    {{
      "text": "One short factual statement.",
      "evidence_ids": ["E1"]
    }}
  ]
}}

IMPORTANT CLAIM RULES:

1. Divide the answer into small, independent factual claims.
2. Each claim must contain ONLY ONE main factual point.
3. Never combine multiple responsibilities into one long claim.
4. If the question asks for multiple items, create a separate claim
   for each supported item.
5. Do not create duplicate claims.
6. Do not include unrelated information.
7. Do not add facts from outside the evidence.

IMPORTANT CITATION RULES:

1. Every claim must have at least one supporting evidence ID.
2. Use all relevant evidence when it supports different claims.
3. A claim may contain multiple evidence IDs if multiple passages
   support that same claim.
4. Do not assign an evidence ID unless its passage supports the claim.
5. Use only these available IDs: {", ".join(valid_ids)}.
6. Never invent evidence IDs.

If the evidence cannot answer the question, return:

{{"claims": []}}

Return JSON only. Do not use Markdown code fences.

SUPPLIED EVIDENCE:

{context}

QUESTION:

{QUESTION}
"""

    response = ollama.chat(
        model="qwen2.5:1.5b",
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

    print("\nRAW MODEL OUTPUT:")
    print("-" * 80)
    print(raw_output)

    print("\nCLAIM VALIDATION:")
    print("-" * 80)

    try:

        data = json.loads(raw_output)

        claims = data.get("claims", [])

        if not isinstance(claims, list):
            raise ValueError("'claims' must be a list.")

        print("Valid JSON: YES")
        print(f"Number of claims: {len(claims)}")

        for index, claim in enumerate(claims, start=1):

            if not isinstance(claim, dict):
                print(f"\nClaim {index}: Invalid claim structure")
                continue

            claim_text = claim.get("text", "")
            evidence_ids = claim.get("evidence_ids", [])

            if not isinstance(evidence_ids, list):
                evidence_ids = []

            valid_citations = [
                evidence_id
                for evidence_id in evidence_ids
                if evidence_id in valid_ids
            ]

            invalid_citations = [
                evidence_id
                for evidence_id in evidence_ids
                if evidence_id not in valid_ids
            ]

            print(f"\nClaim {index}: {claim_text}")
            print(f"Evidence IDs: {evidence_ids}")
            print(f"Valid IDs: {valid_citations}")
            print(f"Invalid IDs: {invalid_citations}")

            if not claim_text:
                print("WARNING: Empty claim")

            if not valid_citations:
                print("WARNING: Claim has no valid evidence citation")

    except (json.JSONDecodeError, ValueError, AttributeError) as error:

        print("Validation failed.")
        print(f"Error: {error}")

    print("\nAvailable evidence IDs:")
    print(valid_ids)


if __name__ == "__main__":
    main()
