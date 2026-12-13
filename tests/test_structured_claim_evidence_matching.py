
import csv
import re
from pathlib import Path

from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import (
    extract_structured_units,
)


# ============================================================
# CONFIGURATION
# ============================================================

DOCUMENT_ID = "case_study_diya"
TOP_K = 5

REPORT_DIR = Path("reports")
CSV_PATH = REPORT_DIR / "structured_claim_evidence_matching.csv"


# ============================================================
# CLAIMS AND EXPECTED EVIDENCE
# ============================================================

CLAIMS = [
    {
        "id": 1,
        "query": "AWS customers protecting account credentials and identities",
        "claim": "Protect account credentials and identities.",
        "expected_evidence": "Protect account credentials and identities.",
    },
    {
        "id": 2,
        "query": "AWS customers configuring IAM permissions",
        "claim": "Configure IAM permissions correctly.",
        "expected_evidence": "Configure IAM permissions correctly.",
    },
    {
        "id": 3,
        "query": "AWS customers securing operating systems and applications",
        "claim": "Secure operating systems and applications where applicable.",
        "expected_evidence": "Secure operating systems and applications where applicable.",
    },
    {
        "id": 4,
        "query": "AWS customers protecting application data",
        "claim": "Protect application data.",
        "expected_evidence": "Protect application data.",
    },
    {
        "id": 5,
        "query": "AWS customers configuring network controls",
        "claim": "Configure network controls.",
        "expected_evidence": "Configure network controls.",
    },
    {
        "id": 6,
        "query": "AWS customers enabling encryption",
        "claim": "Enable suitable encryption.",
        "expected_evidence": "Enable suitable encryption.",
    },
    {
        "id": 7,
        "query": "AWS customers monitoring activity and responding to security events",
        "claim": "Monitor activity and respond to security events.",
        "expected_evidence": "Monitor activity and respond to security events.",
    },
]


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_text(text):
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def exact_evidence_match(expected, extracted):
    """
    Check whether the expected evidence appears in the
    extracted evidence unit.

    This is a literal evidence check, not semantic entailment.
    """

    expected_normalized = normalize_text(expected)
    extracted_normalized = normalize_text(extracted)

    return (
        expected_normalized == extracted_normalized
        or expected_normalized in extracted_normalized
    )


# ============================================================
# CLAIM-SPECIFIC RETRIEVAL
# ============================================================

def retrieve_claim_evidence(claim_info):

    results = search_documents(
        claim_info["query"],
        n_results=TOP_K,
        document_id=DOCUMENT_ID,
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    extracted_units = []
    passage_details = []

    for rank, (document, metadata) in enumerate(
        zip(documents, metadatas),
        start=1,
    ):

        metadata = metadata or {}

        try:
            page = int(metadata.get("page", -1))
        except (TypeError, ValueError):
            page = -1

        source = metadata.get("source", "")
        document_id = metadata.get("document_id", DOCUMENT_ID)

        passage_details.append({
            "rank": rank,
            "page": page,
            "source": source,
        })

        units = extract_structured_units(
            text=document,
            page=page,
            source=source,
            document_id=document_id,
        )

        for unit in units:
            unit["retrieval_rank"] = rank
            extracted_units.append(unit)

    return passage_details, extracted_units


# ============================================================
# MATCH EXPECTED EVIDENCE
# ============================================================

def find_exact_matches(expected_evidence, units):

    matches = []

    for unit in units:

        if exact_evidence_match(
            expected_evidence,
            unit["evidence"],
        ):
            matches.append(unit)

    matches.sort(
        key=lambda unit: (
            unit["retrieval_rank"],
            unit["page"],
        )
    )

    return matches


# ============================================================
# CSV REPORT
# ============================================================

def save_csv(rows):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "claim_id",
        "claim",
        "query",
        "retrieval_rank",
        "page",
        "heading",
        "section_type",
        "evidence_type",
        "expected_evidence",
        "extracted_evidence",
        "exact_match",
        "customer_heading_preserved",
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
        writer.writerows(rows)

    print(f"\nCSV saved: {CSV_PATH}")


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("\nSTRUCTURED CLAIM-LEVEL EVIDENCE MATCHING")
    print("=" * 90)

    csv_rows = []

    exact_claim_hits = 0
    correctly_scoped_hits = 0

    passage_ranks = []

    for claim_info in CLAIMS:

        claim_id = claim_info["id"]
        claim = claim_info["claim"]
        expected = claim_info["expected_evidence"]

        print("\n" + "=" * 90)
        print(f"CLAIM {claim_id}: {claim}")
        print(f"QUERY: {claim_info['query']}")

        passages, units = retrieve_claim_evidence(claim_info)

        print(f"\nRetrieved passages: {len(passages)}")
        print(f"Extracted evidence units: {len(units)}")

        print("Retrieved pages:", [
            passage["page"] for passage in passages
        ])

        matches = find_exact_matches(expected, units)

        if matches:

            exact_claim_hits += 1

            best_match = matches[0]
            passage_ranks.append(best_match["retrieval_rank"])

            correctly_scoped = any(
                unit["section_type"] == "CUSTOMER RESPONSIBILITIES"
                and unit["page"] == 19
                for unit in matches
            )

            if correctly_scoped:
                correctly_scoped_hits += 1

            print("\n<EXACT EVIDENCE FOUND>")

            for match in matches:

                print(
                    f"\nPassage rank: {match['retrieval_rank']}"
                )
                print(f"Page: {match['page']}")
                print(f"Heading: {match['heading']}")
                print(f"Section: {match['section_type']}")
                print(f"Type: {match['evidence_type']}")
                print(f"Evidence: {match['evidence']}")

                csv_rows.append({
                    "claim_id": claim_id,
                    "claim": claim,
                    "query": claim_info["query"],
                    "retrieval_rank": match["retrieval_rank"],
                    "page": match["page"],
                    "heading": match["heading"],
                    "section_type": match["section_type"],
                    "evidence_type": match["evidence_type"],
                    "expected_evidence": expected,
                    "extracted_evidence": match["evidence"],
                    "exact_match": True,
                    "customer_heading_preserved": (
                        match["section_type"]
                        == "CUSTOMER RESPONSIBILITIES"
                        and match["page"] == 19
                    ),
                })

            print(
                "\nCustomer responsibility heading preserved:",
                correctly_scoped,
            )

        else:

            print("\n<EXACT EVIDENCE NOT FOUND>")

            print("\nTop extracted evidence candidates:")

            for unit in units[:5]:
                print(
                    f"- Page {unit['page']} | "
                    f"Rank {unit['retrieval_rank']} | "
                    f"{unit['section_type']} | "
                    f"{unit['evidence']}"
                )

            csv_rows.append({
                "claim_id": claim_id,
                "claim": claim,
                "query": claim_info["query"],
                "retrieval_rank": "",
                "page": "",
                "heading": "",
                "section_type": "",
                "evidence_type": "",
                "expected_evidence": expected,
                "extracted_evidence": "",
                "exact_match": False,
                "customer_heading_preserved": False,
            })

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    total_claims = len(CLAIMS)

    exact_coverage = exact_claim_hits / total_claims
    scoped_coverage = correctly_scoped_hits / total_claims

    average_rank = (
        sum(passage_ranks) / len(passage_ranks)
        if passage_ranks
        else 0
    )

    print("\n" + "=" * 90)
    print("FINAL EVALUATION")
    print("=" * 90)

    print(f"Total claims: {total_claims}")

    print(
        f"Exact evidence retrieved: "
        f"{exact_claim_hits}/{total_claims}"
    )

    print(
        f"Exact evidence retrieval coverage: "
        f"{exact_coverage:.2%}"
    )

    print(
        f"Evidence with customer heading preserved: "
        f"{correctly_scoped_hits}/{total_claims}"
    )

    print(
        f"Correctly scoped evidence coverage: "
        f"{scoped_coverage:.2%}"
    )

    print(
        f"Average exact evidence passage rank: "
        f"{average_rank:.2f}"
    )

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    save_csv(csv_rows)

    print("\n" + "=" * 90)
    print("EXPERIMENT COMPLETED")
    print("=" * 90)

    print(
        "Note: Exact text matching verifies evidence retrieval, "
        "not full semantic support or factual correctness."
    )


if __name__ == "__main__":
    main()
