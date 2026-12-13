
import json
import re
import time

import ollama

from rag.retriever import search_documents


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "qwen2.5:1.5b"
DOCUMENT_ID = "case_study_diya"

TOP_K = 3
MAX_CLAIMS = 3
REQUEST_TIMEOUT = 90.0

QUESTIONS = [
    "IAM permissions",
    "How does AWS encryption protect sensitive data?",
    "How can organizations prevent phishing attacks?"
]


# ============================================================
# JSON OUTPUT SCHEMA
# ============================================================

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "maxItems": MAX_CLAIMS,
            "items": {
                "type": "object",
                "properties": {
                    "claim": {
                        "type": "string"
                    },
                    "evidence_ids": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        },
                        "maxItems": 2
                    }
                },
                "required": ["claim", "evidence_ids"],
                "additionalProperties": False
            }
        }
    },
    "required": ["claims"],
    "additionalProperties": False
}


# ============================================================
# PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a document question-answering assistant.

Answer the user's question using ONLY the supplied document evidence.

Rules:
1. Answer only what the question asks.
2. Do not add unrelated information.
3. Do not use outside knowledge.
4. Do not repeat the same idea.
5. Write short, clear factual claims.
6. Use no more than three claims.
7. Every claim must be supported by at least one evidence ID.
8. Use only evidence IDs provided in the context.
9. If the evidence does not answer the question, return an empty claims array.
10. Return valid JSON matching the supplied schema.
"""


# ============================================================
# HELPERS
# ============================================================

def extract_response_content(response):
    """Extract generated text from the Ollama response."""

    message = response.get("message", {})
    return message.get("content", "").strip()


def validate_claims(data, valid_evidence_ids):
    """Validate claims and remove invalid or duplicate claims."""

    if not isinstance(data, dict):
        raise ValueError("JSON output must be an object.")

    claims = data.get("claims")

    if not isinstance(claims, list):
        raise ValueError("'claims' must be a list.")

    accepted = []
    rejected = []
    seen_claims = set()

    for item in claims:
        if not isinstance(item, dict):
            rejected.append("Invalid claim structure.")
            continue

        claim = item.get("claim")
        evidence_ids = item.get("evidence_ids")

        if not isinstance(claim, str) or not claim.strip():
            rejected.append("Empty or invalid claim.")
            continue

        if not isinstance(evidence_ids, list) or not evidence_ids:
            rejected.append("Claim has no evidence IDs.")
            continue

        valid_ids = [
            evidence_id
            for evidence_id in evidence_ids
            if isinstance(evidence_id, str)
            and evidence_id in valid_evidence_ids
        ]

        if not valid_ids:
            rejected.append("Claim has no valid evidence IDs.")
            continue

        normalized_claim = re.sub(
            r"\s+",
            " ",
            claim.strip().lower()
        )

        if normalized_claim in seen_claims:
            rejected.append("Duplicate claim.")
            continue

        seen_claims.add(normalized_claim)

        accepted.append({
            "claim": claim.strip(),
            "evidence_ids": valid_ids
        })

    return accepted, rejected


# ============================================================
# RUN ONE QUESTION
# ============================================================

def run_question(client, question, question_number):

    print("\n" + "=" * 75)
    print(f"QUESTION {question_number}/{len(QUESTIONS)}: {question}")
    print("=" * 75)

    start_time = time.perf_counter()

    try:
        # ----------------------------------------------------
        # 1. Retrieve document evidence
        # ----------------------------------------------------

        retrieval_start = time.perf_counter()

        results = search_documents(
            question,
            n_results=TOP_K,
            document_id=DOCUMENT_ID
        )

        retrieval_time = time.perf_counter() - retrieval_start

        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]

        documents = documents[0] if documents else []
        metadatas = metadatas[0] if metadatas else []

        if not documents:
            print("STATUS: NO EVIDENCE FOUND")
            print(f"Retrieval: {retrieval_time:.2f} seconds")
            return

        # ----------------------------------------------------
        # 2. Build evidence context
        # ----------------------------------------------------

        context_parts = []
        evidence_metadata = {}

        for index, document in enumerate(documents):

            metadata = (
                metadatas[index]
                if index < len(metadatas)
                else {}
            )

            metadata = metadata or {}

            evidence_id = f"E{index + 1}"

            page = metadata.get("page", "Unknown")
            source = metadata.get("source", "Unknown")

            context_parts.append(
                f"[{evidence_id}]\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Evidence:\n{document}"
            )

            evidence_metadata[evidence_id] = {
                "page": page,
                "source": source
            }

        context = "\n\n".join(context_parts)

        # ----------------------------------------------------
        # 3. Generate structured answer
        # ----------------------------------------------------

        prompt = f"""
{SYSTEM_PROMPT}

USER QUESTION:
{question}

DOCUMENT EVIDENCE:

{context}

Return only JSON matching the required schema.
"""

        generation_start = time.perf_counter()

        response = client.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            format=OUTPUT_SCHEMA,
            options={
                "temperature": 0,
                "num_predict": 512
            }
        )

        generation_time = time.perf_counter() - generation_start

        # ----------------------------------------------------
        # 4. Read model response
        # ----------------------------------------------------

        raw_output = extract_response_content(response)

        if not raw_output:
            raise ValueError("The model returned an empty response.")

        data = json.loads(raw_output)

        # ----------------------------------------------------
        # 5. Validate generated claims
        # ----------------------------------------------------

        valid_evidence_ids = set(evidence_metadata.keys())

        accepted_claims, rejected_claims = validate_claims(
            data,
            valid_evidence_ids
        )

        # ----------------------------------------------------
        # 6. Display answer and evaluation information
        # ----------------------------------------------------

        total_time = time.perf_counter() - start_time

        done_reason = response.get("done_reason", "Unknown")
        output_tokens = response.get("eval_count", "Unknown")

        print("\nGENERATED ANSWER:")

        if accepted_claims:

            for index, item in enumerate(accepted_claims, start=1):

                citation_text = ", ".join(item["evidence_ids"])

                print(
                    f"{index}. {item['claim']} "
                    f"[{citation_text}]"
                )

        else:
            print("No supported claims were generated.")

        print("\nEVIDENCE SOURCES:")

        used_ids = set()

        for item in accepted_claims:
            used_ids.update(item["evidence_ids"])

        for evidence_id in sorted(used_ids):
            metadata = evidence_metadata[evidence_id]

            print(
                f"{evidence_id}: "
                f"Page {metadata['page']} | "
                f"{metadata['source']}"
            )

        print("\nEVALUATION:")
        print(f"Accepted claims: {len(accepted_claims)}")
        print(f"Rejected claims: {len(rejected_claims)}")
        print(f"Finish reason: {done_reason}")
        print(f"Output tokens: {output_tokens}")

        print("\nTIMING:")
        print(f"Retrieval: {retrieval_time:.2f} seconds")
        print(f"Generation: {generation_time:.2f} seconds")
        print(f"Total: {total_time:.2f} seconds")

        print("\nSTATUS: SUCCESS")

        if rejected_claims:
            print("\nREJECTED CLAIM DETAILS:")
            for reason in rejected_claims:
                print(f"- {reason}")

    except json.JSONDecodeError as error:

        total_time = time.perf_counter() - start_time

        print("\nSTATUS: INVALID JSON")
        print(f"Error: {error}")
        print(f"Total time: {total_time:.2f} seconds")

    except Exception as error:

        total_time = time.perf_counter() - start_time

        print("\nSTATUS: FAILED")
        print(f"Error: {type(error).__name__}: {error}")
        print(f"Total time: {total_time:.2f} seconds")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("STRUCTURED ANSWER TIMING EVALUATION")
    print("=" * 75)

    print(f"Model: {MODEL_NAME}")
    print(f"Document: {DOCUMENT_ID}")
    print(f"Top K: {TOP_K}")
    print(f"Maximum claims: {MAX_CLAIMS}")
    print(f"Questions: {len(QUESTIONS)}")
    print(f"HTTP request timeout: {REQUEST_TIMEOUT} seconds")

    client = ollama.Client(timeout=REQUEST_TIMEOUT)

    for index, question in enumerate(QUESTIONS, start=1):
        run_question(client, question, index)

    print("\n" + "=" * 75)
    print("EVALUATION FINISHED")
    print("=" * 75)


if __name__ == "__main__":
    main()
