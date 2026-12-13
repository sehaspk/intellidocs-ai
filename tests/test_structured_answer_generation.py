
import json
import ollama

from rag.retriever import search_documents


MODEL_NAME = "qwen2.5:1.5b"
DOCUMENT_ID = "case_study_diya"

QUESTION = "What are the responsibilities of AWS customers?"


def main():

    print("=" * 85)
    print("SEVEN-CLAIM STRUCTURED GENERATION EXPERIMENT")
    print("=" * 85)

    results = search_documents(
        QUESTION,
        n_results=5,
        document_id=DOCUMENT_ID
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]

    if not documents:
        print("No evidence retrieved.")
        return

    evidence_map = {}
    context_parts = []

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        evidence_id = f"E{index + 1}"

        evidence_map[evidence_id] = {
            "text": document,
            "page": metadata.get("page", "?"),
            "source": metadata.get("source", "Unknown")
        }

        context_parts.append(
            f"[{evidence_id}] Page {metadata.get('page', '?')}\n"
            f"{document}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are IntelliDocs AI.

Answer the question using only the supplied document evidence.

IMPORTANT TASK:

The document contains a section titled "Customer Responsibilities".

That section has seven separate responsibility bullets.

You MUST create exactly seven separate claims, with one claim
corresponding to each responsibility bullet.

Do not combine responsibilities.

The seven claims must cover these separate topics:

1. Account credentials and identities.
2. IAM permissions.
3. Operating systems and applications.
4. Application data.
5. Network controls.
6. Encryption.
7. Monitoring and security incident response.

Use the document's actual wording and meaning.
Do not add information that the evidence does not contain.

Return valid JSON using this structure:

{{
  "answer": "A concise answer summarizing the seven responsibilities.",
  "claims": [
    {{
      "claim": "One responsibility only.",
      "evidence_ids": ["E1"]
    }}
  ]
}}

STRICT RULES:

- Return exactly seven claims.
- Each claim must describe only one responsibility.
- Each claim must have its own evidence assignment.
- Use only evidence IDs supplied in the context.
- Cite only evidence that supports the specific claim.
- Do not invent facts.
- Return JSON only, without Markdown fences.

DOCUMENT EVIDENCE:

{context}

QUESTION:

{QUESTION}
"""

    print("\nGenerating answer...")

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        format="json",
        options={"temperature": 0}
    )

    raw_output = response["message"]["content"]

    print("\nRAW MODEL OUTPUT")
    print("=" * 85)
    print(raw_output)

    print("\nCLAIM VALIDATION")
    print("=" * 85)

    try:

        parsed = json.loads(raw_output)
        claims = parsed.get("claims", [])

        print("Valid JSON: YES")
        print("Expected claims: 7")
        print("Generated claims:", len(claims))

        print("\nANSWER:")
        print(parsed.get("answer", ""))

        valid_ids = set(evidence_map.keys())

        for index, item in enumerate(claims, start=1):

            claim = item.get("claim", "")
            evidence_ids = item.get("evidence_ids", [])

            print(f"\nCLAIM {index}: {claim}")
            print("Evidence IDs:", evidence_ids)

            for evidence_id in evidence_ids:

                if evidence_id not in valid_ids:
                    print("INVALID EVIDENCE ID")
                    continue

                evidence = evidence_map[evidence_id]

                print(
                    f"Source: {evidence['source']} | "
                    f"Page: {evidence['page']}"
                )

                print("Evidence:", evidence["text"])

        print("\nCLAIM COUNT CHECK:",
              "PASS" if len(claims) == 7 else "FAIL")

    except (json.JSONDecodeError, AttributeError, TypeError) as error:

        print("STRUCTURED OUTPUT FAILED:", error)

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
