
import os
import csv

from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import (
    extract_structured_units,
)

DOCUMENT_ID = "case_study_diya"
TOP_K = 5
OUTPUT_FILE = "reports/responsibility_scope_discrimination.csv"

SECTION_PREFIXES = {
    "CUSTOMER RESPONSIBILITIES": "AWS customer responsibility",
    "AWS RESPONSIBILITIES": "AWS responsibility",
}


def get_page(metadata):
    page = metadata.get("page")

    if page is None:
        page = metadata.get("page_number", "")

    try:
        return int(page)
    except (TypeError, ValueError):
        return page


def normalize(text):
    return " ".join(str(text or "").lower().split()).strip()


def retrieve_page_19_units():
    query = (
        "AWS Shared Responsibility Model "
        "AWS responsibilities Customer Responsibilities"
    )

    results = search_documents(
        query,
        n_results=10,
        document_id=DOCUMENT_ID,
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    units_by_section = {
        "CUSTOMER RESPONSIBILITIES": [],
        "AWS RESPONSIBILITIES": [],
    }

    for document, metadata in zip(documents, metadatas):
        page = get_page(metadata)

        if page != 19:
            continue

        units = extract_structured_units(
            document,
            page,
            metadata.get("source", ""),
            metadata.get("document_id", DOCUMENT_ID),
        )

        for unit in units:
            section = unit.get("section_type", "")
            evidence = unit.get("evidence", "").strip()

            if (
                section in units_by_section
                and evidence
            ):
                units_by_section[section].append(unit)

    for section, units in units_by_section.items():
        unique = {}
        for unit in units:
            unique[normalize(unit["evidence"])] = unit
        units_by_section[section] = list(unique.values())

    return units_by_section


def evaluate_query(query, expected, expected_section):
    results = search_documents(
        query,
        n_results=TOP_K,
        document_id=DOCUMENT_ID,
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    matches = []

    for rank, (document, metadata) in enumerate(
        zip(documents, metadatas),
        start=1,
    ):
        page = get_page(metadata)

        units = extract_structured_units(
            document,
            page,
            metadata.get("source", ""),
            metadata.get("document_id", DOCUMENT_ID),
        )

        for unit in units:
            if normalize(unit.get("evidence")) == normalize(expected):
                matches.append({
                    "rank": rank,
                    "page": unit.get("page", page),
                    "heading": unit.get("heading", ""),
                    "section_type": unit.get("section_type", ""),
                })

    if not matches:
        return {
            "found": False,
            "rank": "",
            "page": "",
            "heading": "",
            "section_type": "",
            "correct_scope": False,
        }

    best = min(matches, key=lambda item: item["rank"])

    correct_scope = (
        best["section_type"] == expected_section
    )

    return {
        "found": True,
        "rank": best["rank"],
        "page": best["page"],
        "heading": best["heading"],
        "section_type": best["section_type"],
        "correct_scope": correct_scope,
    }


def summarize(title, rows):
    total = len(rows)
    found = sum(row["found"] for row in rows)
    scoped = sum(
        row["found"] and row["correct_scope"]
        for row in rows
    )

    ranks = [
        row["rank"]
        for row in rows
        if row["found"]
    ]

    average_rank = sum(ranks) / len(ranks) if ranks else 0

    print(f"\n{title}")
    print("-" * 70)
    print(f"Evidence retrieved: {found}/{total}")
    print(f"Evidence coverage: {found / total:.2%}" if total else "No evidence")
    print(f"Correct scope: {scoped}/{total}")
    print(f"Correct scope coverage: {scoped / total:.2%}" if total else "No evidence")
    print(f"Average evidence rank: {average_rank:.2f}")


def main():
    print("=" * 85)
    print("RESPONSIBILITY SCOPE DISCRIMINATION")
    print("=" * 85)

    units_by_section = retrieve_page_19_units()

    for section, units in units_by_section.items():
        print(f"\n{section}: {len(units)} evidence units")

    total_units = sum(len(units) for units in units_by_section.values())

    if total_units == 0:
        print(
            "\nPage 19 responsibility evidence was not retrieved. "
            "No evaluation was performed."
        )
        return

    rows = []
    baseline_results = []
    scoped_results = []

    for section, units in units_by_section.items():
        prefix = SECTION_PREFIXES[section]

        for index, unit in enumerate(units, start=1):
            expected = unit["evidence"]

            baseline_query = f"AWS {expected}"
            scoped_query = f"{prefix} {expected}"

            print("\n" + "=" * 85)
            print(f"EXPECTED SECTION: {section}")
            print(f"EVIDENCE {index}: {expected}")

            baseline = evaluate_query(
                baseline_query,
                expected,
                section,
            )

            scoped = evaluate_query(
                scoped_query,
                expected,
                section,
            )

            baseline_results.append(baseline)
            scoped_results.append(scoped)

            for strategy, query, result in [
                ("BASELINE", baseline_query, baseline),
                ("SCOPE_AWARE", scoped_query, scoped),
            ]:
                print(
                    f"{strategy}: "
                    f"Found={result['found']} | "
                    f"Rank={result['rank']} | "
                    f"Retrieved section={result['section_type']} | "
                    f"Correct scope={result['correct_scope']}"
                )

                rows.append({
                    "expected_section": section,
                    "expected_evidence": expected,
                    "strategy": strategy,
                    "query": query,
                    "evidence_found": result["found"],
                    "evidence_rank": result["rank"],
                    "evidence_page": result["page"],
                    "retrieved_heading": result["heading"],
                    "retrieved_section": result["section_type"],
                    "correct_scope": result["correct_scope"],
                })

    print("\n" + "=" * 85)
    print("FINAL COMPARISON")
    print("=" * 85)

    summarize("BASELINE", baseline_results)
    summarize("SCOPE-AWARE RETRIEVAL", scoped_results)

    os.makedirs("reports", exist_ok=True)

    fieldnames = [
        "expected_section",
        "expected_evidence",
        "strategy",
        "query",
        "evidence_found",
        "evidence_rank",
        "evidence_page",
        "retrieved_heading",
        "retrieved_section",
        "correct_scope",
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV saved: {OUTPUT_FILE}")
    print("\nEXPERIMENT COMPLETED")
    print(
        "Note: This uses extracted evidence text as query material. "
        "It tests scope discrimination, not natural-language generalization."
    )


if __name__ == "__main__":
    main()
