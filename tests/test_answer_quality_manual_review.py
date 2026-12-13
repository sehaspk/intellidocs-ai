
import csv
import json
from pathlib import Path

from rag.retriever import search_documents
from rag.answer_generator import generate_answer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DOCUMENT_ID = "case_study_diya"
TOP_K = 5

EVALUATION_CASES = [
    {
        "query": "What are the responsibilities of AWS customers?",
        "relevant_pages": [4, 19, 24],
    },
    {
        "query": "IAM permissions",
        "relevant_pages": [7, 19, 27, 29, 31],
    },
    {
        "query": "MFA",
        "relevant_pages": [8, 18, 21, 27, 29, 30],
    },
    {
        "query": "CloudTrail monitoring",
        "relevant_pages": [6, 12, 18, 31, 33],
    },
    {
        "query": "DDoS attacks",
        "relevant_pages": [5, 15, 25, 31],
    },
    {
        "query": "How does AWS encryption protect sensitive data?",
        "relevant_pages": [8, 9, 21, 28],
    },
    {
        "query": "How should organizations manage cryptographic keys?",
        "relevant_pages": [8, 9],
    },
    {
        "query": "What network security controls does AWS provide?",
        "relevant_pages": [6, 9, 19, 20, 30],
    },
    {
        "query": "How do backups and disaster recovery protect cloud systems?",
        "relevant_pages": [10, 11, 28, 30, 31],
    },
    {
        "query": "What are the steps in incident response?",
        "relevant_pages": [13, 23, 29],
    },
    {
        "query": "What causes data breaches in cloud environments?",
        "relevant_pages": [14, 23, 25, 31],
    },
    {
        "query": "What are ISO 27001 and SOC 2?",
        "relevant_pages": [17],
    },
    {
        "query": "How does security governance improve cloud security?",
        "relevant_pages": [20, 21],
    },
    {
        "query": "How can organizations prevent phishing attacks?",
        "relevant_pages": [21, 31],
    },
    {
        "query": "How should third-party cloud access be managed?",
        "relevant_pages": [7, 16],
    },
]


# --------------------------------------------------
# RESULT EXTRACTION
# --------------------------------------------------

def extract_answer_and_sources(result):
    """
    Handles common answer-generator return formats:
    dictionary, tuple, string, or object.
    """

    answer = ""
    sources = []

    if isinstance(result, dict):
        for key in ("answer", "response", "generated_answer", "content", "text"):
            if result.get(key) is not None:
                answer = result[key]
                break

        sources = (
            result.get("sources")
            or result.get("citations")
            or result.get("source_documents")
            or []
        )

    elif isinstance(result, tuple):
        if len(result) > 0:
            answer = result[0]

        if len(result) > 1:
            sources = result[1]

    elif isinstance(result, str):
        answer = result

    else:
        answer = getattr(result, "answer", None)
        if answer is None:
            answer = getattr(result, "content", None)
        if answer is None:
            answer = str(result)

        sources = getattr(result, "sources", [])

    if not isinstance(answer, str):
        answer = str(answer)

    return answer, sources


# --------------------------------------------------
# EVIDENCE EXTRACTION
# --------------------------------------------------

def extract_retrieved_evidence(results):
    evidence = []

    documents = results.get("documents", [[]])
    metadatas = results.get("metadatas", [[]])

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []

    for index, document in enumerate(documents):
        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        )

        evidence.append({
            "page": metadata.get("page", "Unknown"),
            "source": metadata.get("source", "Unknown"),
            "document_id": metadata.get("document_id", "Unknown"),
            "text": document,
        })

    return evidence


# --------------------------------------------------
# MANUAL REVIEW REPORT
# --------------------------------------------------

def main():

    project_root = Path(__file__).resolve().parents[1]
    reports_folder = project_root / "reports"

    reports_folder.mkdir(parents=True, exist_ok=True)

    output_file = reports_folder / "answer_quality_manual_review.csv"

    report_rows = []
    successful = 0
    failed = 0

    print("\nMANUAL ANSWER QUALITY AUDIT")
    print("=" * 75)
    print(f"Document: {DOCUMENT_ID}")
    print(f"Evaluation queries: {len(EVALUATION_CASES)}")
    print(f"Retrieved evidence per query: {TOP_K}")
    print("=" * 75)

    for index, case in enumerate(EVALUATION_CASES, start=1):

        question = case["query"]
        relevant_pages = case["relevant_pages"]

        print(f"\n[{index}/{len(EVALUATION_CASES)}] Processing:")
        print(question)

        row = {
            "query": question,
            "expected_relevant_pages": json.dumps(relevant_pages),
            "generated_answer": "",
            "answer_sources": "",
            "retrieved_pages": "",
            "retrieved_evidence": "",
            "factual_correctness_0_5": "",
            "relevance_0_5": "",
            "completeness_0_5": "",
            "groundedness_0_5": "",
            "citation_support_0_5": "",
            "unsupported_or_hallucinated_claims": "",
            "corrections_or_notes": "",
            "overall_decision": "",
            "error": "",
        }

        try:
            # Retrieve evidence
            retrieval_results = search_documents(
                question,
                n_results=TOP_K,
                document_id=DOCUMENT_ID,
            )

            evidence = extract_retrieved_evidence(retrieval_results)

            # Generate answer
            answer_result = generate_answer(
                question,
                document_id=DOCUMENT_ID,
            )

            answer, answer_sources = extract_answer_and_sources(
                answer_result
            )

            retrieved_pages = [
                item["page"] for item in evidence
            ]

            row["generated_answer"] = answer
            row["answer_sources"] = json.dumps(
                answer_sources,
                ensure_ascii=False,
                default=str,
            )
            row["retrieved_pages"] = json.dumps(
                retrieved_pages,
                ensure_ascii=False,
                default=str,
            )
            row["retrieved_evidence"] = json.dumps(
                evidence,
                ensure_ascii=False,
                default=str,
            )

            successful += 1
            print("Status: SUCCESS")

        except Exception as error:
            failed += 1
            row["error"] = str(error)
            print(f"Status: FAILED - {error}")

        report_rows.append(row)

    # Write CSV report
    fieldnames = list(report_rows[0].keys())

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(report_rows)

    # Final summary
    print("\n" + "=" * 75)
    print("MANUAL AUDIT REPORT GENERATED")
    print("=" * 75)

    print(f"Total queries: {len(EVALUATION_CASES)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    print(f"\nReport location:\n{output_file}")

    print("\nOpen this CSV file in Excel.")
    print("Review each answer and fill in the manual scoring columns.")


if __name__ == "__main__":
    main()
