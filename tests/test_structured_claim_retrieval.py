
import csv
from pathlib import Path

from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import (
    extract_structured_units,
)


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

REPORT_DIR = Path("reports")
CSV_PATH = REPORT_DIR / "structured_claim_retrieval.csv"


CLAIM_CASES = [
    {
        "claim": "Protect account credentials and identities.",
        "query": "AWS customers protecting account credentials and identities",
    },
    {
        "claim": "Configure IAM permissions correctly.",
        "query": "AWS customers configuring IAM permissions",
    },
    {
        "claim": "Secure operating systems and applications where applicable.",
        "query": "AWS customers securing operating systems and applications",
    },
    {
        "claim": "Protect application data.",
        "query": "AWS customers protecting application data",
    },
    {
        "claim": "Configure network controls.",
        "query": "AWS customers configuring network controls",
    },
    {
        "claim": "Enable suitable encryption.",
        "query": "AWS customers enabling encryption",
    },
    {
        "claim": "Monitor activity and respond to security events.",
        "query": "AWS customers monitoring activity and responding to security events",
    },
]


def normalize(text):
    return " ".join(
        str(text).lower().strip().rstrip(".").split()
    )


def main():

    print("\nSTRUCTURED CLAIM-SPECIFIC RETRIEVAL EVALUATION")
    print("=" * 85)

    all_rows = []

    found_count = 0

    for index, case in enumerate(CLAIM_CASES, start=1):

        claim = case["claim"]
        query = case["query"]

        print("\n" + "-" * 85)
        print(f"CLAIM {index}: {claim}")
        print(f"QUERY: {query}")

        results = search_documents(
            query,
            n_results=TOP_K,
            document_id=DOCUMENT_ID,
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        extracted_units = []

        retrieved_pages = []

        for document, metadata in zip(documents, metadatas):

            metadata = metadata or {}

            try:
                page = int(metadata.get("page", -1))
            except (TypeError, ValueError):
                page = -1

            retrieved_pages.append(page)

            units = extract_structured_units(
                text=document,
                page=page,
                source=metadata.get("source", ""),
                document_id=metadata.get(
                    "document_id",
                    DOCUMENT_ID,
                ),
            )

            extracted_units.extend(units)

        expected = normalize(claim)

        matching_units = [
            unit for unit in extracted_units
            if unit["section_type"] == "CUSTOMER RESPONSIBILITIES"
            and normalize(unit["evidence"]) == expected
        ]

        found = len(matching_units) > 0

        if found:
            found_count += 1

        status = "FOUND" if found else "NOT FOUND"

        print(f"Retrieved pages: {retrieved_pages}")
        print(f"Extracted evidence units: {len(extracted_units)}")
        print(f"Direct customer evidence: {status}")

        for unit in matching_units:
            print(
                f"Matched page {unit['page']}: "
                f"{unit['evidence']}"
            )

        if not found:
            print("Customer-responsibility evidence candidates:")

            candidates = [
                unit for unit in extracted_units
                if unit["section_type"] == "CUSTOMER RESPONSIBILITIES"
            ]

            if candidates:
                for unit in candidates:
                    print(
                        f"- Page {unit['page']}: "
                        f"{unit['evidence']}"
                    )
            else:
                print("- No customer responsibility section retrieved.")

        all_rows.append({
            "claim_number": index,
            "claim": claim,
            "query": query,
            "retrieved_pages": ", ".join(
                str(page) for page in retrieved_pages
            ),
            "extracted_evidence_units": len(extracted_units),
            "direct_evidence_found": found,
            "matching_evidence": " | ".join(
                unit["evidence"] for unit in matching_units
            ),
            "matching_pages": ", ".join(
                str(unit["page"]) for unit in matching_units
            ),
        })

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "claim_number",
        "claim",
        "query",
        "retrieved_pages",
        "extracted_evidence_units",
        "direct_evidence_found",
        "matching_evidence",
        "matching_pages",
    ]

    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 85)
    print("EXPERIMENT SUMMARY")
    print("=" * 85)

    print(f"Total claims: {len(CLAIM_CASES)}")
    print(f"Direct evidence found: {found_count}")
    print(f"Direct evidence missed: {len(CLAIM_CASES) - found_count}")

    recall = found_count / len(CLAIM_CASES)

    print(f"Direct evidence retrieval coverage: {recall:.2%}")

    print(f"\nCSV saved: {CSV_PATH}")

    print("\n" + "=" * 85)
    print("EXPERIMENT COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
