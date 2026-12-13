
import csv
from pathlib import Path

from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import extract_structured_units


DOCUMENT_ID = "case_study_diya"
SOURCE = "Case_Study_Diya.pdf"
TOP_K = 5

GENERAL_CASES = [
    ("What are the responsibilities of AWS customers?",
     "AWS Shared Responsibility Model customer responsibilities security of cloud configurations and data",
     [4, 19, 24]),
    ("IAM permissions",
     "AWS Identity and Access Management IAM permissions users roles policies least privilege access control",
     [7, 19, 27, 29, 31]),
    ("MFA",
     "Multi-factor authentication MFA account identity security authentication protection",
     [8, 18, 21, 27, 29, 30]),
    ("CloudTrail monitoring",
     "AWS CloudTrail activity monitoring audit logs security event detection and tracking",
     [6, 12, 18, 31, 33]),
    ("DDoS attacks",
     "Distributed Denial of Service DDoS attacks network threats and cloud protection",
     [5, 15, 25, 31]),
    ("How does AWS encryption protect sensitive data?",
     "AWS data encryption sensitive information protection encryption at rest and in transit",
     [8, 9, 21, 28]),
    ("How should organizations manage cryptographic keys?",
     "Cryptographic key management AWS Key Management Service KMS key protection rotation and access",
     [8, 9]),
    ("What network security controls does AWS provide?",
     "AWS network security controls VPC Security Groups Network ACLs traffic filtering and access",
     [6, 9, 19, 20, 30]),
    ("How do backups and disaster recovery protect cloud systems?",
     "Cloud backup data recovery disaster recovery business continuity resilience and restoration",
     [10, 11, 28, 30, 31]),
    ("What are the steps in incident response?",
     "Cybersecurity incident response preparation detection analysis containment eradication recovery lessons learned",
     [13, 23, 29]),
    ("What causes data breaches in cloud environments?",
     "Cloud data breach causes security misconfiguration exposed storage weak authentication unauthorized access",
     [14, 23, 25, 31]),
    ("What are ISO 27001 and SOC 2?",
     "ISO IEC 27001 and SOC 2 information security standards compliance certification audit requirements",
     [17]),
    ("How does security governance improve cloud security?",
     "Cloud security governance policies risk management organizational controls compliance and accountability",
     [20, 21]),
    ("How can organizations prevent phishing attacks?",
     "Phishing attack prevention awareness email security suspicious links authentication and user protection",
     [21, 31]),
    ("How should third-party cloud access be managed?",
     "Third-party vendor cloud access management IAM permissions external users roles and least privilege",
     [7, 16]),
]

RESPONSIBILITY_CASES = [
    {
        "claim": "Protect account credentials and identities.",
        "baseline": "AWS customers protecting account credentials and identities",
        "reformulated": "AWS customer responsibility protecting account credentials and identities",
    },
    {
        "claim": "Configure IAM permissions correctly.",
        "baseline": "AWS customers configuring IAM permissions",
        "reformulated": "AWS customer responsibility configuring IAM permissions correctly",
    },
    {
        "claim": "Secure operating systems and applications where applicable.",
        "baseline": "AWS customers securing operating systems and applications",
        "reformulated": "AWS customer responsibility securing operating systems and applications",
    },
    {
        "claim": "Protect application data.",
        "baseline": "AWS customers protecting application data",
        "reformulated": "AWS customer responsibility protect application data",
    },
    {
        "claim": "Configure network controls.",
        "baseline": "AWS customers configuring network controls",
        "reformulated": "AWS customer responsibility configuring network controls",
    },
    {
        "claim": "Enable suitable encryption.",
        "baseline": "AWS customers enabling encryption",
        "reformulated": "AWS customer responsibility enabling suitable encryption",
    },
    {
        "claim": "Monitor activity and respond to security events.",
        "baseline": "AWS customers monitoring activity and responding to security events",
        "reformulated": "AWS customer responsibility monitoring activity responding to security events",
    },
]


def normalize(text):
    return " ".join(
        (text or "").lower().strip().rstrip(".").split()
    )


def get_page(metadata):
    value = metadata.get("page", metadata.get("page_number"))

    try:
        return int(value) if value is not None else None
    except (ValueError, TypeError):
        return None


def retrieve(query):
    results = search_documents(
        query,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )
    return results["documents"][0], results["metadatas"][0]


def evaluate_general(query, relevant_pages):
    _, metadatas = retrieve(query)
    pages = [get_page(metadata) for metadata in metadatas]

    relevant = set(relevant_pages)

    precision = sum(
        page in relevant for page in pages
    ) / TOP_K

    recall = (
        len(set(pages).intersection(relevant)) / len(relevant)
    )

    mrr = 0.0
    for rank, page in enumerate(pages, start=1):
        if page in relevant:
            mrr = 1 / rank
            break

    return {
        "pages": pages,
        "precision_at_5": precision,
        "recall_at_5": recall,
        "mrr": mrr,
    }


def evaluate_responsibility(query, expected_claim):
    documents, metadatas = retrieve(query)

    pages = []
    evidence_rank = None
    matched_evidence = ""

    for rank, (document, metadata) in enumerate(
        zip(documents, metadatas), start=1
    ):
        pages.append(get_page(metadata))

        units = extract_structured_units(
            document,
            metadata,
            SOURCE,
            DOCUMENT_ID
        )

        for unit in units:
            if unit.get("section_type") != "CUSTOMER RESPONSIBILITIES":
                continue

            evidence = unit.get(
                "text",
                unit.get("evidence", "")
            )

            if normalize(evidence) == normalize(expected_claim):
                if evidence_rank is None:
                    evidence_rank = rank
                    matched_evidence = evidence

    return {
        "pages": pages,
        "page_19_retrieved": 19 in pages,
        "direct_evidence_found": evidence_rank is not None,
        "evidence_rank": evidence_rank,
        "matched_evidence": matched_evidence,
    }


def main():
    print("\nSELECTIVE QUERY REFORMULATION EXPERIMENT")
    print("=" * 90)

    general_rows = []
    responsibility_rows = []

    # Part A: General retrieval
    print("\nPART A: GENERAL RETRIEVAL")

    for index, (original, reformulated, relevant) in enumerate(
        GENERAL_CASES, start=1
    ):
        print(f"\nQuery {index}: {original}")

        for approach in [
            "baseline",
            "always_reformulated",
            "selective"
        ]:
            if approach == "always_reformulated":
                query = reformulated
            else:
                query = original

            result = evaluate_general(query, relevant)

            print(
                f"{approach}: pages={result['pages']} "
                f"P@5={result['precision_at_5']:.2f} "
                f"R@5={result['recall_at_5']:.2f} "
                f"MRR={result['mrr']:.2f}"
            )

            general_rows.append({
                "query_number": index,
                "query": original,
                "approach": approach,
                "search_query": query,
                "retrieved_pages": str(result["pages"]),
                "precision_at_5": result["precision_at_5"],
                "recall_at_5": result["recall_at_5"],
                "mrr": result["mrr"],
            })

    # Part B: Responsibility retrieval
    print("\n" + "=" * 90)
    print("PART B: RESPONSIBILITY RETRIEVAL")

    for index, case in enumerate(RESPONSIBILITY_CASES, start=1):
        print(f"\nClaim {index}: {case['claim']}")

        for approach in [
            "baseline",
            "always_reformulated",
            "selective"
        ]:
            if approach == "baseline":
                query = case["baseline"]
            else:
                query = case["reformulated"]

            result = evaluate_responsibility(
                query,
                case["claim"]
            )

            print(
                f"{approach}: pages={result['pages']} "
                f"direct_evidence={result['direct_evidence_found']} "
                f"rank={result['evidence_rank']}"
            )

            responsibility_rows.append({
                "claim_number": index,
                "claim": case["claim"],
                "approach": approach,
                "search_query": query,
                "retrieved_pages": str(result["pages"]),
                "page_19_retrieved": result["page_19_retrieved"],
                "direct_evidence_found": result["direct_evidence_found"],
                "evidence_rank": result["evidence_rank"] or "",
                "matched_evidence": result["matched_evidence"],
            })

    # Part C: General retrieval summary
    print("\n" + "=" * 90)
    print("PART C: GENERAL RETRIEVAL SUMMARY")

    summaries = {}

    for approach in [
        "baseline",
        "always_reformulated",
        "selective"
    ]:
        selected = [
            row for row in general_rows
            if row["approach"] == approach
        ]

        count = len(selected)

        summary = {
            "precision": sum(
                row["precision_at_5"] for row in selected
            ) / count,

            "recall": sum(
                row["recall_at_5"] for row in selected
            ) / count,

            "mrr": sum(
                row["mrr"] for row in selected
            ) / count,
        }

        summaries[approach] = summary

        print(f"\n{approach.upper()}")
        print(f"Mean Precision@5: {summary['precision']:.4f}")
        print(f"Mean Recall@5: {summary['recall']:.4f}")
        print(f"Mean MRR: {summary['mrr']:.4f}")

    # Part D: Responsibility summary
    print("\n" + "=" * 90)
    print("PART D: RESPONSIBILITY EVIDENCE SUMMARY")

    for approach in [
        "baseline",
        "always_reformulated",
        "selective"
    ]:
        selected = [
            row for row in responsibility_rows
            if row["approach"] == approach
        ]

        found = sum(
            row["direct_evidence_found"] for row in selected
        )

        ranks = [
            row["evidence_rank"]
            for row in selected
            if row["evidence_rank"] != ""
        ]

        average_rank = (
            sum(ranks) / len(ranks) if ranks else None
        )

        print(f"\n{approach.upper()}")
        print(f"Direct evidence found: {found}/7")
        print(f"Direct evidence coverage: {found / 7 * 100:.2f}%")
        print(f"Average evidence rank: {average_rank}")

    # Part E: CSV report
    output_path = Path(
        "reports/selective_query_reformulation.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
    "evaluation_type",
    "query_number",
    "claim_number",
    "query",
    "claim",
    "approach",
    "search_query",
    "retrieved_pages",
    "precision_at_5",
    "recall_at_5",
    "mrr",
    "page_19_retrieved",
    "direct_evidence_found",
    "evidence_rank",
    "matched_evidence",
    ]
    rows = []

    for row in general_rows:
        rows.append({
            "evaluation_type": "general",
            **row,
        })

    for row in responsibility_rows:
        rows.append({
            "evaluation_type": "responsibility",
            **row,
        })

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 90)
    print(f"CSV saved: {output_path}")
    print("EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
