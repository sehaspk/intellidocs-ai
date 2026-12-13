
import csv
import re
from pathlib import Path

from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import extract_structured_units


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

CLAIMS = [
    {
        "claim": "Protect account credentials and identities.",
        "query": "AWS customers protecting account credentials and identities",
        "expected": "Protect account credentials and identities.",
    },
    {
        "claim": "Configure IAM permissions correctly.",
        "query": "AWS customers configuring IAM permissions",
        "expected": "Configure IAM permissions correctly.",
    },
    {
        "claim": "Secure operating systems and applications where applicable.",
        "query": "AWS customers securing operating systems and applications",
        "expected": "Secure operating systems and applications where applicable.",
    },
    {
        "claim": "Protect application data.",
        "query": "AWS customers protecting application data",
        "expected": "Protect application data.",
    },
    {
        "claim": "Configure network controls.",
        "query": "AWS customers configuring network controls",
        "expected": "Configure network controls.",
    },
    {
        "claim": "Enable suitable encryption.",
        "query": "AWS customers enabling encryption",
        "expected": "Enable suitable encryption.",
    },
    {
        "claim": "Monitor activity and respond to security events.",
        "query": "AWS customers monitoring activity and responding to security events",
        "expected": "Monitor activity and respond to security events.",
    },
]


def normalize_text(text):
    text = (text or "").lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip().rstrip(".")


def get_first_result(result, key):
    values = result.get(key, [])
    if values and isinstance(values[0], list):
        return values[0]
    return values


def evaluate_query(query, expected):
    result = search_documents(
        query,
        n_results=TOP_K,
        document_id=DOCUMENT_ID,
    )

    documents = get_first_result(result, "documents")
    metadatas = get_first_result(result, "metadatas")

    expected_normalized = normalize_text(expected)

    found = False
    exact_rank = ""
    exact_page = ""
    exact_heading = ""
    exact_section = ""
    exact_evidence = ""

    extracted_count = 0

    for index, document in enumerate(documents):
        metadata = metadatas[index] if index < len(metadatas) else {}

        page = metadata.get("page", metadata.get("page_number", ""))
        source = metadata.get("source", "")
        document_id = metadata.get("document_id", DOCUMENT_ID)

        units = extract_structured_units(
            text=document,
            page=page,
            source=source,
            document_id=document_id,
        )

        extracted_count += len(units)

        for unit in units:
            evidence = unit.get("evidence", "")

            if normalize_text(evidence) == expected_normalized:
                found = True
                exact_rank = index + 1
                exact_page = unit.get("page", page)
                exact_heading = unit.get("heading", "")
                exact_section = unit.get("section_type", "")
                exact_evidence = evidence
                break

        if found:
            break

    return {
        "found": found,
        "rank": exact_rank,
        "page": exact_page,
        "heading": exact_heading,
        "section": exact_section,
        "evidence": exact_evidence,
        "extracted_count": extracted_count,
        "retrieved_pages": [
            metadata.get("page", metadata.get("page_number", ""))
            for metadata in metadatas
        ],
    }


def main():
    print("\nSTRUCTURED CLAIM REFORMULATION EVALUATION")
    print("=" * 90)

    all_rows = []

    for number, item in enumerate(CLAIMS, start=1):
        claim = item["claim"]
        baseline_query = item["query"]

        # Responsibility-aware query variant.
        reformulated_query = (
            "AWS customer responsibility "
            + claim.lower().rstrip(".")
        )

        print("\n" + "=" * 90)
        print(f"CLAIM {number}: {claim}")

        variants = [
            ("BASELINE", baseline_query),
            ("REFORMULATED", reformulated_query),
        ]

        for variant_name, query in variants:
            result = evaluate_query(query, item["expected"])

            scoped = (
                result["found"]
                and result["section"] == "CUSTOMER RESPONSIBILITIES"
            )

            print(f"\n{variant_name}")
            print(f"Query: {query}")
            print(f"Exact evidence found: {result['found']}")
            print(f"Retrieved pages: {result['retrieved_pages']}")

            if result["found"]:
                print(f"Evidence rank: {result['rank']}")
                print(f"Evidence page: {result['page']}")
                print(f"Heading: {result['heading']}")
                print(f"Section: {result['section']}")
                print(f"Correct customer scope: {scoped}")
                print(f"Evidence: {result['evidence']}")
            else:
                print("Exact evidence was not retrieved.")

            all_rows.append({
                "claim_number": number,
                "claim": claim,
                "variant": variant_name,
                "query": query,
                "exact_evidence_found": result["found"],
                "evidence_rank": result["rank"],
                "evidence_page": result["page"],
                "heading": result["heading"],
                "section": result["section"],
                "correct_customer_scope": scoped,
                "evidence": result["evidence"],
                "retrieved_pages": str(result["retrieved_pages"]),
            })

    print("\n" + "=" * 90)
    print("FINAL COMPARISON")
    print("=" * 90)

    for variant in ["BASELINE", "REFORMULATED"]:
        rows = [row for row in all_rows if row["variant"] == variant]

        found_rows = [
            row for row in rows
            if row["exact_evidence_found"]
        ]

        scoped_rows = [
            row for row in rows
            if row["correct_customer_scope"]
        ]

        ranks = [
            int(row["evidence_rank"])
            for row in found_rows
        ]

        average_rank = (
            sum(ranks) / len(ranks)
            if ranks else 0
        )

        print(f"\n{variant}")
        print(f"Exact evidence: {len(found_rows)}/7")
        print(f"Exact evidence coverage: {len(found_rows) / 7:.2%}")
        print(f"Correctly scoped evidence: {len(scoped_rows)}/7")
        print(f"Average exact evidence rank: {average_rank:.2f}")

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    output_file = reports_dir / "structured_claim_reformulation.csv"

    fieldnames = [
        "claim_number",
        "claim",
        "variant",
        "query",
        "exact_evidence_found",
        "evidence_rank",
        "evidence_page",
        "heading",
        "section",
        "correct_customer_scope",
        "evidence",
        "retrieved_pages",
    ]

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nCSV saved: {output_file}")
    print("\nEXPERIMENT COMPLETED")
    print(
        "Note: Exact evidence retrieval and heading preservation "
        "do not independently prove semantic support."
    )


if __name__ == "__main__":
    main()
