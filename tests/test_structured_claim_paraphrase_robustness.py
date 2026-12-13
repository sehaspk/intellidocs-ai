
import csv
import os
import re
import unicodedata

from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import (
    extract_structured_units,
)


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

OUTPUT_FILE = "reports/structured_claim_paraphrase_robustness.csv"


CLAIMS = [
    {
        "claim": "Protect account credentials and identities.",
        "expected": "Protect account credentials and identities.",
        "queries": [
            "How should AWS customers protect their account credentials?",
            "Who is responsible for protecting AWS account identities?",
            "What must customers do to secure their cloud account access?",
        ],
    },
    {
        "claim": "Configure IAM permissions correctly.",
        "expected": "Configure IAM permissions correctly.",
        "queries": [
            "Who should configure IAM permissions in AWS?",
            "How must customers manage identity and access permissions?",
            "What access control tasks are AWS customers responsible for?",
        ],
    },
    {
        "claim": "Secure operating systems and applications where applicable.",
        "expected": "Secure operating systems and applications where applicable.",
        "queries": [
            "Who is responsible for securing operating systems and applications?",
            "What must customers do to protect their cloud operating systems?",
            "Who manages application and operating system security in AWS?",
        ],
    },
    {
        "claim": "Protect application data.",
        "expected": "Protect application data.",
        "queries": [
            "Who is responsible for protecting data used by applications?",
            "What must AWS customers do to secure their application information?",
            "Which party handles protection of customer application data?",
        ],
    },
    {
        "claim": "Configure network controls.",
        "expected": "Configure network controls.",
        "queries": [
            "Who configures network security controls in AWS?",
            "What network protection settings must customers manage?",
            "Who is responsible for customer-side cloud network configuration?",
        ],
    },
    {
        "claim": "Enable suitable encryption.",
        "expected": "Enable suitable encryption.",
        "queries": [
            "Who must enable encryption for customer data?",
            "What encryption responsibilities belong to AWS customers?",
            "Who decides and configures suitable data encryption?",
        ],
    },
    {
        "claim": "Monitor activity and respond to security events.",
        "expected": "Monitor activity and respond to security events.",
        "queries": [
            "Who monitors security activity and handles incidents?",
            "What must customers do when suspicious cloud activity occurs?",
            "Who is responsible for monitoring and responding to security events?",
        ],
    },
]


def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def get_page(metadata):
    page = metadata.get("page")

    if page is None:
        page = metadata.get("page_number", "")

    try:
        return int(page)
    except (TypeError, ValueError):
        return page


def evaluate_query(query, expected):
    results = search_documents(
        query,
        n_results=TOP_K,
        document_id=DOCUMENT_ID,
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    exact_matches = []

    for rank, (document, metadata) in enumerate(
        zip(documents, metadatas),
        start=1,
    ):
        page = get_page(metadata)
        source = metadata.get("source", "")
        document_id = metadata.get("document_id", DOCUMENT_ID)

        units = extract_structured_units(
            document,
            page,
            source,
            document_id,
        )

        for unit in units:
            evidence = unit.get("evidence", "")

            if normalize_text(evidence) == normalize_text(expected):
                correct_scope = (
                    unit.get("section_type")
                    == "CUSTOMER RESPONSIBILITIES"
                    and normalize_text(unit.get("heading", ""))
                    == normalize_text("Customer Responsibilities")
                )

                exact_matches.append({
                    "rank": rank,
                    "page": unit.get("page", page),
                    "heading": unit.get("heading", ""),
                    "section_type": unit.get("section_type", ""),
                    "evidence": evidence,
                    "correct_scope": correct_scope,
                })

    if exact_matches:
        best_match = min(exact_matches, key=lambda item: item["rank"])
    else:
        best_match = None

    return {
        "found": best_match is not None,
        "rank": best_match["rank"] if best_match else "",
        "page": best_match["page"] if best_match else "",
        "heading": best_match["heading"] if best_match else "",
        "section_type": best_match["section_type"] if best_match else "",
        "correct_scope": best_match["correct_scope"] if best_match else False,
        "evidence": best_match["evidence"] if best_match else "",
        "retrieved_pages": [
            get_page(metadata) for metadata in metadatas
        ],
    }


def calculate_metrics(results):
    total = len(results)

    found = sum(row["found"] for row in results)

    correctly_scoped = sum(
        row["found"] and row["correct_scope"]
        for row in results
    )

    successful_ranks = [
        row["rank"]
        for row in results
        if row["found"]
    ]

    average_rank = (
        sum(successful_ranks) / len(successful_ranks)
        if successful_ranks
        else 0
    )

    return {
        "total": total,
        "found": found,
        "coverage": found / total if total else 0,
        "correctly_scoped": correctly_scoped,
        "scoped_coverage": (
            correctly_scoped / total if total else 0
        ),
        "average_rank": average_rank,
    }


def print_metrics(title, results):
    metrics = calculate_metrics(results)

    print(f"\n{title}")
    print("-" * 75)
    print(
        f"Exact evidence retrieved: "
        f"{metrics['found']}/{metrics['total']}"
    )
    print(
        f"Exact evidence coverage: "
        f"{metrics['coverage']:.2%}"
    )
    print(
        f"Correctly scoped evidence: "
        f"{metrics['correctly_scoped']}/{metrics['total']}"
    )
    print(
        f"Correctly scoped coverage: "
        f"{metrics['scoped_coverage']:.2%}"
    )
    print(
        f"Average exact evidence rank: "
        f"{metrics['average_rank']:.2f}"
    )


def main():
    print("=" * 90)
    print("STRUCTURED CLAIM PARAPHRASE ROBUSTNESS EVALUATION")
    print("=" * 90)

    baseline_results = []
    reformulated_results = []
    csv_rows = []

    for claim_number, claim_data in enumerate(CLAIMS, start=1):
        claim = claim_data["claim"]
        expected = claim_data["expected"]

        print("\n" + "=" * 90)
        print(f"CLAIM {claim_number}: {claim}")
        print("=" * 90)

        for variant_number, original_query in enumerate(
            claim_data["queries"],
            start=1,
        ):
            reformulated_query = (
                f"AWS customer responsibility {original_query}"
            )

            print(f"\nVARIANT {variant_number}")
            print(f"Original query: {original_query}")
            print(f"Reformulated query: {reformulated_query}")

            baseline = evaluate_query(original_query, expected)
            reformulated = evaluate_query(
                reformulated_query,
                expected,
            )

            baseline_results.append(baseline)
            reformulated_results.append(reformulated)

            for strategy, query, result in [
                ("BASELINE", original_query, baseline),
                (
                    "REFORMULATED",
                    reformulated_query,
                    reformulated,
                ),
            ]:
                status = (
                    "FOUND"
                    if result["found"]
                    else "NOT FOUND"
                )

                scope_status = (
                    "CORRECT"
                    if result["correct_scope"]
                    else "NOT VERIFIED"
                )

                print(
                    f"{strategy}: {status} | "
                    f"Rank: {result['rank']} | "
                    f"Page: {result['page']} | "
                    f"Scope: {scope_status}"
                )

                if result["found"]:
                    print(f"Evidence: {result['evidence']}")

                csv_rows.append({
                    "claim_number": claim_number,
                    "claim": claim,
                    "variant_number": variant_number,
                    "strategy": strategy,
                    "query": query,
                    "exact_evidence_found": result["found"],
                    "evidence_rank": result["rank"],
                    "evidence_page": result["page"],
                    "heading": result["heading"],
                    "section_type": result["section_type"],
                    "correct_customer_scope": result["correct_scope"],
                    "evidence": result["evidence"],
                    "retrieved_pages": str(result["retrieved_pages"]),
                })

    print("\n" + "=" * 90)
    print("FINAL COMPARISON")
    print("=" * 90)

    print_metrics("BASELINE", baseline_results)
    print_metrics("RESPONSIBILITY-AWARE REFORMULATION", reformulated_results)

    os.makedirs("reports", exist_ok=True)

    fieldnames = [
        "claim_number",
        "claim",
        "variant_number",
        "strategy",
        "query",
        "exact_evidence_found",
        "evidence_rank",
        "evidence_page",
        "heading",
        "section_type",
        "correct_customer_scope",
        "evidence",
        "retrieved_pages",
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nCSV saved: {OUTPUT_FILE}")

    print("\nEXPERIMENT COMPLETED")
    print(
        "Note: Exact text retrieval and heading preservation "
        "do not independently prove semantic support or factual correctness."
    )


if __name__ == "__main__":
    main()
