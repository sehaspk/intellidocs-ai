
from tests.test_context_aware_evidence_matching import (
    build_evidence,
    match_question,
)


# ============================================================
# CONFIGURATION
# ============================================================

QUESTIONS = [
    "How does encryption protect sensitive data?",
    "How can organizations prevent phishing attacks?",
    "What are the steps in incident response?",
]


# ============================================================
# ANSWER CONSTRUCTION
# ============================================================

def clean_evidence(text):
    """Clean whitespace without changing the original meaning."""

    return " ".join((text or "").split()).strip()


def construct_evidence_answer(question, evidence_units):
    """
    Build an answer directly from matched document evidence.

    No LLM generation is used.
    Citations are attached using the original page metadata.
    """

    result = match_question(question, evidence_units)

    predicted_section = result["predicted_section"]
    selected_evidence = result["evidence"]

    if not predicted_section or not selected_evidence:
        return {
            "status": "NOT_FOUND",
            "answer": (
                "The information was not found in the "
                "uploaded documents."
            ),
            "sources": [],
            "evidence_count": 0,
        }

    answer_parts = []
    sources = []
    seen_evidence = set()
    seen_sources = set()

    for unit in selected_evidence:

        evidence_text = clean_evidence(
            unit.get("evidence", "")
        )

        if not evidence_text:
            continue

        normalized = evidence_text.lower()

        if normalized in seen_evidence:
            continue

        seen_evidence.add(normalized)

        page = unit.get("page", "Unknown")
        source = unit.get("source", "Unknown document")
        document_id = unit.get(
            "document_id",
            "Unknown document ID"
        )

        answer_parts.append(
            f"{evidence_text} [Page {page}]"
        )

        source_key = (
            source,
            page,
            document_id
        )

        if source_key not in seen_sources:
            seen_sources.add(source_key)

            sources.append({
                "source": source,
                "page": page,
                "document_id": document_id,
            })

    if not answer_parts:
        return {
            "status": "NOT_FOUND",
            "answer": (
                "The information was not found in the "
                "uploaded documents."
            ),
            "sources": [],
            "evidence_count": 0,
        }

    return {
        "status": "SUCCESS",
        "answer": "\n\n".join(answer_parts),
        "sources": sources,
        "evidence_count": len(answer_parts),
    }


# ============================================================
# DISPLAY
# ============================================================

def display_result(question, result):

    print("\n" + "=" * 75)
    print(f"QUESTION: {question}")
    print("=" * 75)

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCE REFERENCES:")

    if result["sources"]:

        for source in result["sources"]:
            print(
                f"- {source['source']} | "
                f"Page {source['page']} | "
                f"Document ID: {source['document_id']}"
            )

    else:
        print("No sources available.")

    print("\nEVALUATION:")
    print(f"Status: {result['status']}")
    print(f"Evidence units used: {result['evidence_count']}")


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 75)
    print("EVIDENCE-FIRST ANSWER GENERATION")
    print("=" * 75)

    print("\nLoading extracted document evidence...")

    evidence_units = build_evidence()

    print(
        f"Total extracted evidence units: "
        f"{len(evidence_units)}"
    )

    successful = 0
    failed = 0

    for question in QUESTIONS:

        result = construct_evidence_answer(
            question,
            evidence_units
        )

        display_result(question, result)

        if result["status"] == "SUCCESS":
            successful += 1
        else:
            failed += 1

    total = len(QUESTIONS)

    print("\n" + "=" * 75)
    print("FINAL EVALUATION")
    print("=" * 75)

    print(f"Questions tested: {total}")
    print(f"Successful answers: {successful}")
    print(f"Not found: {failed}")

    if total:
        print(
            f"Success rate: "
            f"{successful / total * 100:.2f}%"
        )

    print("\nIMPORTANT:")
    print("Answers are extracted directly from document evidence.")
    print("No LLM-generated claims or citations are used.")
    print("This is an experimental implementation, not production code.")

    print("=" * 75)


if __name__ == "__main__":
    main()
