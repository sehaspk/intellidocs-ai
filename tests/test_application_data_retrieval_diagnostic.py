
import csv
from pathlib import Path

from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import extract_structured_units


DOCUMENT_ID = "case_study_diya"
TOP_K = 5
SOURCE = "Case_Study_Diya.pdf"

QUERY_VARIANTS = [
    "AWS customers protecting application data",
    "AWS customer responsibility protect application data",
    "AWS customers responsible for protecting data",
    "AWS customer data protection responsibilities",
    "How should AWS customers protect their application data?",
    "AWS customers securing data and applications",
    "Protect application data in the AWS Shared Responsibility Model",
]


def normalize(text):
    return " ".join(
        (text or "").lower().strip().rstrip(".").split()
    )


def get_page(metadata):
    return metadata.get(
        "page",
        metadata.get("page_number", "?")
    )


def get_unit_text(unit):
    return unit.get("text", unit.get("evidence", ""))


def main():
    print("\nAPPLICATION DATA RETRIEVAL DIAGNOSTIC")
    print("=" * 85)

    report_rows = []

    for index, query in enumerate(QUERY_VARIANTS, start=1):
        results = search_documents(
            query,
            n_results=TOP_K,
            document_id=DOCUMENT_ID
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        retrieved_pages = []
        matched_evidence = []

        for document, metadata in zip(documents, metadatas):
            page = get_page(metadata)
            retrieved_pages.append(page)

            units = extract_structured_units(
                document,
                metadata,
                SOURCE,
                DOCUMENT_ID
            )

            for unit in units:
                section_type = unit.get("section_type", "")
                evidence_text = get_unit_text(unit)

                if (
                    section_type == "CUSTOMER RESPONSIBILITIES"
                    and normalize(evidence_text)
                    == normalize("Protect application data.")
                ):
                    matched_evidence.append({
                        "page": page,
                        "evidence": evidence_text
                    })

        found = len(matched_evidence) > 0

        print("\n" + "-" * 85)
        print(f"QUERY {index}: {query}")
        print(f"Retrieved pages: {retrieved_pages}")
        print(f"Page 19 retrieved: {'YES' if 19 in retrieved_pages else 'NO'}")
        print(f"Exact customer evidence: {'FOUND' if found else 'NOT FOUND'}")

        for match in matched_evidence:
            print(
                f"Matched page {match['page']}: "
                f"{match['evidence']}"
            )

        report_rows.append({
            "query": query,
            "retrieved_pages": str(retrieved_pages),
            "page_19_retrieved": 19 in retrieved_pages,
            "direct_evidence_found": found,
            "matched_evidence": (
                matched_evidence[0]["evidence"]
                if matched_evidence else ""
            )
        })

    output_path = Path(
        "reports/application_data_retrieval_diagnostic.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "query",
                "retrieved_pages",
                "page_19_retrieved",
                "direct_evidence_found",
                "matched_evidence"
            ]
        )
        writer.writeheader()
        writer.writerows(report_rows)

    successful = sum(
        row["direct_evidence_found"]
        for row in report_rows
    )

    print("\n" + "=" * 85)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 85)
    print(f"Query variants tested: {len(QUERY_VARIANTS)}")
    print(f"Exact evidence retrieved: {successful}")
    print(
        "Exact evidence retrieval rate: "
        f"{successful / len(QUERY_VARIANTS) * 100:.2f}%"
    )
    print(f"CSV saved: {output_path}")
    print("\nDIAGNOSTIC COMPLETED")


if __name__ == "__main__":
    main()
