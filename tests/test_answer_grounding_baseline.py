
import csv
from pathlib import Path

from rag.retriever import search_documents
from rag.answer_generator import generate_answer


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

EVALUATION_CASES = [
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


def main():

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    output_file = reports_dir / "answer_grounding_baseline.csv"

    rows = []

    print("\nANSWER GROUNDING BASELINE")
    print("=" * 80)
    print(f"Document: {DOCUMENT_ID}")
    print(f"Evaluation queries: {len(EVALUATION_CASES)}")
    print(f"Retrieved evidence per query: {TOP_K}")
    print("=" * 80)

    for index, question in enumerate(EVALUATION_CASES, start=1):

        print(f"\n[{index}/{len(EVALUATION_CASES)}] {question}")

        try:
            # Capture retrieved evidence
            results = search_documents(
                question,
                n_results=TOP_K,
                document_id=DOCUMENT_ID
            )

            documents = results.get("documents") or [[]]
            metadatas = results.get("metadatas") or [[]]

            documents = documents[0] if documents else []
            metadatas = metadatas[0] if metadatas else []

            retrieved_pages = []
            evidence_parts = []

            for i, document in enumerate(documents):

                metadata = (
                    metadatas[i]
                    if i < len(metadatas)
                    else {}
                ) or {}

                page = metadata.get("page", "Unknown")

                retrieved_pages.append(str(page))

                evidence_parts.append(
                    f"PAGE {page}\n{document}"
                )

            # Generate answer using current implementation
            result = generate_answer(
                question,
                document_id=DOCUMENT_ID
            )

            answer = result.get("answer", "")

            sources = result.get("sources", [])

            source_details = []

            for source in sources:
                source_details.append(
                    f"{source.get('source')} - "
                    f"Page {source.get('page')}"
                )

            rows.append({
                "question": question,
                "retrieved_pages": ", ".join(retrieved_pages),
                "retrieved_evidence": "\n\n".join(evidence_parts),
                "generated_answer": answer,
                "returned_sources": " | ".join(source_details),
                "error": ""
            })

            print("Status: SUCCESS")
            print(f"Retrieved pages: {retrieved_pages}")

        except Exception as error:

            rows.append({
                "question": question,
                "retrieved_pages": "",
                "retrieved_evidence": "",
                "generated_answer": "",
                "returned_sources": "",
                "error": str(error)
            })

            print(f"Status: FAILED - {error}")

    fieldnames = [
        "question",
        "retrieved_pages",
        "retrieved_evidence",
        "generated_answer",
        "returned_sources",
        "error"
    ]

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    successful = sum(
        1 for row in rows if not row["error"]
    )

    print("\n" + "=" * 80)
    print("BASELINE EVALUATION COMPLETED")
    print("=" * 80)
    print(f"Successful queries: {successful}/{len(EVALUATION_CASES)}")
    print(f"Failed queries: {len(EVALUATION_CASES) - successful}")
    print(f"Report saved: {output_file}")


if __name__ == "__main__":
    main()
