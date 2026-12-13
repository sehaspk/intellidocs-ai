
import csv
from pathlib import Path

from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import extract_structured_units


DOCUMENT_ID = "case_study_diya"
SOURCE = "Case_Study_Diya.pdf"
TOP_K = 5

CLAIM_CASES = [
    {
        "claim": "Protect account credentials and identities.",
        "evidence": "Protect account credentials and identities.",
        "baseline": "AWS customers protecting account credentials and identities",
        "reformulated": "AWS customer responsibility protecting account credentials and identities",
    },
    {
        "claim": "Configure IAM permissions correctly.",
        "evidence": "Configure IAM permissions correctly.",
        "baseline": "AWS customers configuring IAM permissions",
        "reformulated": "AWS customer responsibility configuring IAM permissions correctly",
    },
    {
        "claim": "Secure operating systems and applications where applicable.",
        "evidence": "Secure operating systems and applications where applicable.",
        "baseline": "AWS customers securing operating systems and applications",
        "reformulated": "AWS customer responsibility securing operating systems and applications",
    },
    {
        "claim": "Protect application data.",
        "evidence": "Protect application data.",
        "baseline": "AWS customers protecting application data",
        "reformulated": "AWS customer responsibility protect application data",
    },
    {
        "claim": "Configure network controls.",
        "evidence": "Configure network controls.",
        "baseline": "AWS customers configuring network controls",
        "reformulated": "AWS customer responsibility configuring network controls",
    },
    {
        "claim": "Enable suitable encryption.",
        "evidence": "Enable suitable encryption.",
        "baseline": "AWS customers enabling encryption",
        "reformulated": "AWS customer responsibility enabling suitable encryption",
    },
    {
        "claim": "Monitor activity and respond to security events.",
        "evidence": "Monitor activity and respond to security events.",
        "baseline": "AWS customers monitoring activity and responding to security events",
        "reformulated": "AWS customer responsibility monitoring activity responding to security events",
    },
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


def evaluate_query(query, expected_evidence):
    results = search_documents(
        query,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    retrieved_pages = []
    evidence_rank = None
    matched_evidence = ""

    for rank, (document, metadata) in enumerate(
        zip(documents, metadatas),
        start=1
    ):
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
                == normalize(expected_evidence)
            ):
                if evidence_rank is None:
                    evidence_rank = rank
                    matched_evidence = evidence_text

    return {
        "retrieved_pages": retrieved_pages,
        "page_19_retrieved": 19 in retrieved_pages,
        "direct_evidence_found": evidence_rank is not None,
        "evidence_rank": evidence_rank,
        "matched_evidence": matched_evidence,
    }


def main():
    print("\nRESPONSIBILITY-AWARE RETRIEVAL EXPERIMENT")
    print("=" * 90)

    report_rows = []

    for index, case in enumerate(CLAIM_CASES, start=1):
        print("\n" + "-" * 90)
        print(f"CLAIM {index}: {case['claim']}")

        for approach in ["baseline", "reformulated"]:
            query = case[approach]

            result = evaluate_query(
                query,
                case["evidence"]
            )

            status = (
                "FOUND"
                if result["direct_evidence_found"]
                else "NOT FOUND"
            )

            print(f"\n{approach.upper()} QUERY:")
            print(query)
            print(f"Retrieved pages: {result['retrieved_pages']}")
            print(
                "Page 19 retrieved: "
                f"{'YES' if result['page_19_retrieved'] else 'NO'}"
            )
            print(f"Direct evidence: {status}")
            print(f"Evidence rank: {result['evidence_rank']}")

            if result["matched_evidence"]:
                print(f"Matched: {result['matched_evidence']}")

            report_rows.append({
                "claim_number": index,
                "claim": case["claim"],
                "approach": approach,
                "query": query,
                "retrieved_pages": str(result["retrieved_pages"]),
                "page_19_retrieved": result["page_19_retrieved"],
                "direct_evidence_found": result["direct_evidence_found"],
                "evidence_rank": result["evidence_rank"] or "",
                "matched_evidence": result["matched_evidence"],
            })

    print("\n" + "=" * 90)
    print("EXPERIMENT SUMMARY")
    print("=" * 90)

    for approach in ["baseline", "reformulated"]:
        rows = [
            row for row in report_rows
            if row["approach"] == approach
        ]

        evidence_found = sum(
            row["direct_evidence_found"] for row in rows
        )

        page_19_count = sum(
            row["page_19_retrieved"] for row in rows
        )

        ranks = [
            row["evidence_rank"]
            for row in rows
            if row["evidence_rank"] != ""
        ]

        average_rank = (
            sum(ranks) / len(ranks)
            if ranks else None
        )

        print(f"\n{approach.upper()}:")
        print(f"Claims tested: {len(rows)}")
        print(f"Page 19 retrieved: {page_19_count}/{len(rows)}")
        print(f"Direct evidence found: {evidence_found}/{len(rows)}")
        print(
            "Direct evidence coverage: "
            f"{evidence_found / len(rows) * 100:.2f}%"
        )
        print(f"Average evidence rank: {average_rank}")

    output_path = Path(
        "reports/responsibility_aware_retrieval.csv"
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
                "claim_number",
                "claim",
                "approach",
                "query",
                "retrieved_pages",
                "page_19_retrieved",
                "direct_evidence_found",
                "evidence_rank",
                "matched_evidence",
            ]
        )
        writer.writeheader()
        writer.writerows(report_rows)

    print(f"\nCSV saved: {output_path}")
    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
