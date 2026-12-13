
import json
import re

import ollama

from rag.retriever import search_documents


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "qwen2.5:1.5b"
DOCUMENT_ID = "case_study_diya"
TOP_K = 5

NOT_FOUND_MESSAGE = (
    "The information was not found in the uploaded documents."
)


# ============================================================
# EVALUATION QUESTIONS
# ============================================================

QUESTIONS = [
    "What are the responsibilities of AWS customers?",
    "IAM permissions",
    "MFA",
    "CloudTrail monitoring",
    "DDoS attacks",
    "How does AWS encryption protect sensitive data?",
    "How should organizations manage cryptographic keys?",
    "What network security controls does AWS provide?",
    "How do backups and disaster recovery protect cloud systems?",
    "What are the steps in incident response?",
    "What causes data breaches in cloud environments?",
    "What are ISO 27001 and SOC 2?",
    "How does security governance improve cloud security?",
    "How can organizations prevent phishing attacks?",
    "How should third-party cloud access be managed?"
]


# ============================================================
# STRUCTURED OUTPUT INSTRUCTIONS
# ============================================================

SYSTEM_PROMPT = """
You are a document question-answering assistant.

You must answer using ONLY the supplied evidence.

Return one valid JSON object.

Required structure:

{
    "answer": "A concise answer",
    "claims": [
        {
            "claim": "One factual statement",
            "evidence_ids": ["E1"]
        }
    ]
}

STRICT RULES:

1. Every factual claim must be supported by supplied evidence.
2. Each claim must include at least one evidence ID.
3. Use only the evidence IDs provided in the context.
4. Never invent evidence IDs.
5. Do not use outside knowledge.
6. Do not make unsupported assumptions.
7. Keep individual claims separate.
8. Do not combine several unrelated responsibilities into one
   vague statement.
9. For questions asking for a list, include each relevant item
   as a separate claim when the evidence provides separate items.
10. If the supplied evidence cannot answer the question,
    return an empty claims array.
11. Do not include Markdown fences or explanations outside JSON.
12. The answer field must summarize the claims, not introduce
    additional unsupported information.
"""


# ============================================================
# JSON PARSING
# ============================================================

def parse_json_response(raw_text):
    """Parse JSON, including a response accidentally wrapped in fences."""

    if not raw_text:
        raise ValueError("The model returned an empty response.")

    cleaned = raw_text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned
    )

    try:
        result = json.loads(cleaned)

    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)

        if not match:
            raise ValueError("No valid JSON object was found.")

        result = json.loads(match.group())

    if not isinstance(result, dict):
        raise ValueError("JSON response must be an object.")

    return result


# ============================================================
# EVIDENCE PREPARATION
# ============================================================

def retrieve_evidence(question):

    results = search_documents(
        question,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []

    evidence_parts = []
    evidence_sources = {}

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        )

        metadata = metadata or {}

        evidence_id = f"E{index + 1}"

        source = metadata.get(
            "source",
            "Unknown document"
        )

        page = metadata.get(
            "page",
            "Unknown"
        )

        document_id = metadata.get(
            "document_id",
            "Unknown document ID"
        )

        evidence_parts.append(
            f"[{evidence_id}]\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Document ID: {document_id}\n"
            f"Evidence: {document}"
        )

        evidence_sources[evidence_id] = {
            "evidence_id": evidence_id,
            "source": source,
            "page": page,
            "document_id": document_id
        }

    return evidence_parts, evidence_sources


# ============================================================
# CITATION VALIDATION
# ============================================================

def validate_claims(claims, evidence_sources):

    if not isinstance(claims, list):
        raise ValueError("The claims field must be a list.")

    valid_ids = set(evidence_sources.keys())

    accepted_claims = []
    rejected_claims = []

    for item in claims:

        if not isinstance(item, dict):
            rejected_claims.append(
                "Claim is not a JSON object."
            )
            continue

        claim_text = item.get(
            "claim",
            item.get("text", "")
        )

        if not isinstance(claim_text, str):
            rejected_claims.append(
                "Claim text is not a string."
            )
            continue

        claim_text = claim_text.strip()

        if not claim_text:
            rejected_claims.append(
                "Empty claim."
            )
            continue

        raw_ids = item.get("evidence_ids", [])

        if isinstance(raw_ids, str):
            raw_ids = [raw_ids]

        if not isinstance(raw_ids, list) or not raw_ids:
            rejected_claims.append(
                f"Claim without evidence IDs: {claim_text}"
            )
            continue

        citation_ids = [
            str(value).strip().upper()
            for value in raw_ids
        ]

        citation_ids = list(dict.fromkeys(citation_ids))

        # Reject a claim if even one supplied ID is invalid.
        if any(
            citation_id not in valid_ids
            for citation_id in citation_ids
        ):
            rejected_claims.append(
                f"Invalid citation ID in claim: {claim_text}"
            )
            continue

        # Remove any citation-like text written directly by the model.
        claim_text = re.sub(
            r"\[E\d+\]",
            "",
            claim_text
        ).strip()

        accepted_claims.append({
            "claim": claim_text,
            "evidence_ids": citation_ids
        })

    return accepted_claims, rejected_claims


# ============================================================
# ANSWER CONSTRUCTION
# ============================================================

def construct_cited_answer(claims):

    answer_parts = []

    for item in claims:

        citation_text = " ".join(
            f"[{evidence_id}]"
            for evidence_id in item["evidence_ids"]
        )

        answer_parts.append(
            f"{item['claim']} {citation_text}"
        )

    return "\n".join(answer_parts)


def collect_sources(claims, evidence_sources):

    used_ids = []

    for item in claims:
        for evidence_id in item["evidence_ids"]:
            if evidence_id not in used_ids:
                used_ids.append(evidence_id)

    return [
        evidence_sources[evidence_id]
        for evidence_id in used_ids
    ]


# ============================================================
# STRUCTURED ANSWER GENERATION
# ============================================================

def generate_structured_answer(question):

    evidence_parts, evidence_sources = retrieve_evidence(
        question
    )

    if not evidence_parts:

        return {
            "status": "NO_EVIDENCE",
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "claims": [],
            "rejected_claims": []
        }

    context = "\n\n".join(evidence_parts)

    user_prompt = f"""
QUESTION:
{question}

UPLOADED DOCUMENT EVIDENCE:

{context}

Return the required JSON object now.
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        format="json",
        options={
            "temperature": 0
        }
    )

    raw_text = response["message"]["content"]

    parsed = parse_json_response(raw_text)

    claims = parsed.get("claims", [])

    accepted_claims, rejected_claims = validate_claims(
        claims,
        evidence_sources
    )

    if not accepted_claims:

        return {
            "status": "NO_VALID_CLAIMS",
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "claims": [],
            "rejected_claims": rejected_claims,
            "raw_json": parsed
        }

    answer = construct_cited_answer(accepted_claims)

    sources = collect_sources(
        accepted_claims,
        evidence_sources
    )

    return {
        "status": "SUCCESS",
        "answer": answer,
        "sources": sources,
        "claims": accepted_claims,
        "rejected_claims": rejected_claims,
        "raw_json": parsed
    }


# ============================================================
# EVALUATION
# ============================================================

def main():

    print("=" * 75)
    print("STRUCTURED ANSWER + CITATION RECOVERY EVALUATION")
    print("=" * 75)

    successful = 0
    no_evidence = 0
    invalid_or_empty = 0
    total_claims = 0
    total_rejected_claims = 0
    total_sources = 0

    for index, question in enumerate(QUESTIONS, start=1):

        print("\n" + "=" * 75)
        print(f"QUESTION {index}/{len(QUESTIONS)}")
        print("=" * 75)

        print(f"Question: {question}")

        try:

            result = generate_structured_answer(question)

            print(f"\nStatus: {result['status']}")

            if result["status"] == "SUCCESS":
                successful += 1

            elif result["status"] == "NO_EVIDENCE":
                no_evidence += 1

            else:
                invalid_or_empty += 1

            print("\nGENERATED ANSWER")
            print(result["answer"])

            print("\nVALIDATED CLAIMS")

            for claim in result["claims"]:

                total_claims += 1

                print(
                    f"- {claim['claim']} "
                    f"| Citations: {claim['evidence_ids']}"
                )

            print("\nRETURNED SOURCES")

            for source in result["sources"]:

                total_sources += 1

                print(
                    f"- {source['evidence_id']}: "
                    f"{source['source']} | "
                    f"Page {source['page']}"
                )

            rejected = result["rejected_claims"]

            total_rejected_claims += len(rejected)

            if rejected:

                print("\nREJECTED CLAIMS")

                for item in rejected:
                    print(f"- {item}")

            if result["status"] != "NO_EVIDENCE":

                print("\nRAW STRUCTURED JSON")
                print(
                    json.dumps(
                        result.get("raw_json", {}),
                        indent=2,
                        ensure_ascii=False
                    )
                )

        except Exception as error:

            invalid_or_empty += 1

            print("\nERROR")
            print(f"{type(error).__name__}: {error}")

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    total = len(QUESTIONS)

    print("\n" + "=" * 75)
    print("FINAL EVALUATION")
    print("=" * 75)

    print(f"Total questions: {total}")
    print(f"Successful structured answers: {successful}")
    print(f"No retrieved evidence: {no_evidence}")
    print(f"Invalid/empty/error results: {invalid_or_empty}")
    print(f"Accepted claims: {total_claims}")
    print(f"Rejected claims: {total_rejected_claims}")
    print(f"Returned citation sources: {total_sources}")

    print("\nSTRUCTURED ANSWER RATE")

    print(
        f"{successful}/{total} "
        f"({successful / total * 100:.2f}%)"
    )

    print("\nIMPORTANT:")
    print(
        "Valid citation IDs only prove that the referenced "
        "evidence exists in the retrieved context."
    )
    print(
        "They do not prove that the evidence actually supports "
        "the generated claim."
    )

    print("=" * 75)


if __name__ == "__main__":
    main()
