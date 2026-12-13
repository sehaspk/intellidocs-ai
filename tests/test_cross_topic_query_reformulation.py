
import csv
from pathlib import Path

from rag.retriever import search_documents


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

EVALUATION_CASES = [
    {
        "query": "What are the responsibilities of AWS customers?",
        "reformulated": "AWS Shared Responsibility Model customer responsibilities security of cloud configurations and data",
        "relevant_pages": [4, 19, 24],
    },
    {
        "query": "IAM permissions",
        "reformulated": "AWS Identity and Access Management IAM permissions users roles policies least privilege access control",
        "relevant_pages": [7, 19, 27, 29, 31],
    },
    {
        "query": "MFA",
        "reformulated": "Multi-factor authentication MFA account identity security authentication protection",
        "relevant_pages": [8, 18, 21, 27, 29, 30],
    },
    {
        "query": "CloudTrail monitoring",
        "reformulated": "AWS CloudTrail activity monitoring audit logs security event detection and tracking",
        "relevant_pages": [6, 12, 18, 31, 33],
    },
    {
        "query": "DDoS attacks",
        "reformulated": "Distributed Denial of Service DDoS attacks network threats and cloud protection",
        "relevant_pages": [5, 15, 25, 31],
    },
    {
        "query": "How does AWS encryption protect sensitive data?",
        "reformulated": "AWS data encryption sensitive information protection encryption at rest and in transit",
        "relevant_pages": [8, 9, 21, 28],
    },
    {
        "query": "How should organizations manage cryptographic keys?",
        "reformulated": "Cryptographic key management AWS Key Management Service KMS key protection rotation and access",
        "relevant_pages": [8, 9],
    },
    {
        "query": "What network security controls does AWS provide?",
        "reformulated": "AWS network security controls VPC Security Groups Network ACLs traffic filtering and access",
        "relevant_pages": [6, 9, 19, 20, 30],
    },
    {
        "query": "How do backups and disaster recovery protect cloud systems?",
        "reformulated": "Cloud backup data recovery disaster recovery business continuity resilience and restoration",
        "relevant_pages": [10, 11, 28, 30, 31],
    },
    {
        "query": "What are the steps in incident response?",
        "reformulated": "Cybersecurity incident response preparation detection analysis containment eradication recovery lessons learned",
        "relevant_pages": [13, 23, 29],
    },
    {
        "query": "What causes data breaches in cloud environments?",
        "reformulated": "Cloud data breach causes security misconfiguration exposed storage weak authentication unauthorized access",
        "relevant_pages": [14, 23, 25, 31],
    },
    {
        "query": "What are ISO 27001 and SOC 2?",
        "reformulated": "ISO IEC 27001 and SOC 2 information security standards compliance certification audit requirements",
        "relevant_pages": [17],
    },
    {
        "query": "How does security governance improve cloud security?",
        "reformulated": "Cloud security governance policies risk management organizational controls compliance and accountability",
        "relevant_pages": [20, 21],
    },
    {
        "query": "How can organizations prevent phishing attacks?",
        "reformulated": "Phishing attack prevention awareness email security suspicious links authentication and user protection",
        "relevant_pages": [21, 31],
    },
    {
        "query": "How should third-party cloud access be managed?",
        "reformulated": "Third-party vendor cloud access management IAM permissions external users roles and least privilege",
        "relevant_pages": [7, 16],
    },
]


def get_page(metadata):
    value = metadata.get(
        "page",
        metadata.get("page_number")
    )

    if value is None:
        return None

    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def evaluate_query(query, relevant_pages):
    results = search_documents(
        query,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    metadatas = results["metadatas"][0]

    retrieved_pages = [
        get_page(metadata)
        for metadata in metadatas
    ]

    relevant_set = set(relevant_pages)
    retrieved_set = set(retrieved_pages)

    relevant_retrieved = [
        page for page in retrieved_pages
        if page in relevant_set
    ]

    relevant_count = len(relevant_retrieved)

    precision = relevant_count / TOP_K

    recall = (
        len(retrieved_set.intersection(relevant_set))
        / len(relevant_set)
        if relevant_set else 0
    )

    reciprocal_rank = 0.0

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_set:
            reciprocal_rank = 1 / rank
            break

    return {
        "retrieved_pages": retrieved_pages,
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "relevant_found": relevant_count > 0,
    }


def main():
    print("\nCROSS-TOPIC QUERY REFORMULATION EVALUATION")
    print("=" * 95)

    report_rows = []

    for index, case in enumerate(EVALUATION_CASES, start=1):
        print("\n" + "-" * 95)
        print(f"QUERY {index}: {case['query']}")
        print(f"Relevant pages: {case['relevant_pages']}")

        for approach in ["baseline", "reformulated"]:
            query = (
                case["query"]
                if approach == "baseline"
                else case["reformulated"]
            )

            result = evaluate_query(
                query,
                case["relevant_pages"]
            )

            print(f"\n{approach.upper()}:")
            print(f"Search query: {query}")
            print(f"Retrieved pages: {result['retrieved_pages']}")
            print(f"Precision@5: {result['precision']:.2f}")
            print(f"Recall@5: {result['recall']:.2f}")
            print(f"MRR: {result['mrr']:.2f}")

            report_rows.append({
                "query_number": index,
                "original_query": case["query"],
                "approach": approach,
                "search_query": query,
                "relevant_pages": str(case["relevant_pages"]),
                "retrieved_pages": str(result["retrieved_pages"]),
                "precision_at_5": result["precision"],
                "recall_at_5": result["recall"],
                "mrr": result["mrr"],
                "relevant_found": result["relevant_found"],
            })

    print("\n" + "=" * 95)
    print("AGGREGATE RESULTS")
    print("=" * 95)

    summaries = {}

    for approach in ["baseline", "reformulated"]:
        rows = [
            row for row in report_rows
            if row["approach"] == approach
        ]

        count = len(rows)

        summary = {
            "precision": sum(
                row["precision_at_5"] for row in rows
            ) / count,

            "recall": sum(
                row["recall_at_5"] for row in rows
            ) / count,

            "mrr": sum(
                row["mrr"] for row in rows
            ) / count,

            "queries_with_relevant_results": sum(
                row["relevant_found"] for row in rows
            ),
        }

        summaries[approach] = summary

        print(f"\n{approach.upper()}:")
        print(f"Mean Precision@5: {summary['precision']:.4f}")
        print(f"Mean Recall@5: {summary['recall']:.4f}")
        print(f"Mean MRR: {summary['mrr']:.4f}")
        print(
            "Queries with relevant results: "
            f"{summary['queries_with_relevant_results']}/{count}"
        )

    print("\n" + "-" * 95)
    print("REFORMULATION IMPROVEMENT")

    for metric in ["precision", "recall", "mrr"]:
        baseline = summaries["baseline"][metric]
        reformulated = summaries["reformulated"][metric]

        difference = reformulated - baseline

        print(
            f"{metric.upper()}: "
            f"{difference:+.4f} "
            f"({difference * 100:+.2f} percentage points)"
        )

    output_path = Path(
        "reports/cross_topic_query_reformulation.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(report_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(report_rows)

    print(f"\nCSV saved: {output_path}")
    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
