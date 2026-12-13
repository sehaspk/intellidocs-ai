
from rag.retriever import search_documents


# Relevance labels are based on inspected document passages.
# A page is relevant if it directly answers the query or provides
# concrete, materially useful supporting information.

EVALUATION_CASES = [
    {
        "query": "What are the responsibilities of AWS customers?",
        "relevant_pages": [4, 19, 24]
    },
    {
        "query": "IAM permissions",
        "relevant_pages": [7, 19, 27, 29, 31]
    },
    {
        "query": "MFA",
        "relevant_pages": [8, 18, 21, 27, 29, 30]
    },
    {
        "query": "CloudTrail monitoring",
        "relevant_pages": [6, 12, 18, 31, 33]
    },
    {
        "query": "DDoS attacks",
        "relevant_pages": [5, 15, 25, 31]
    },
    {
        "query": "How does AWS encryption protect sensitive data?",
        "relevant_pages": [8, 9, 21, 28]
    },
    {
        "query": "How should organizations manage cryptographic keys?",
        "relevant_pages": [8, 9]
    },
    {
        "query": "What network security controls does AWS provide?",
        "relevant_pages": [6, 9, 19, 20, 30]
    },
    {
        "query": "How do backups and disaster recovery protect cloud systems?",
        "relevant_pages": [10, 11, 28, 30, 31]
    },
    {
        "query": "What are the steps in incident response?",
        "relevant_pages": [13, 23, 29]
    },
    {
        "query": "What causes data breaches in cloud environments?",
        "relevant_pages": [14, 23, 25, 31]
    },
    {
        "query": "What are ISO 27001 and SOC 2?",
        "relevant_pages": [17]
    },
    {
        "query": "How does security governance improve cloud security?",
        "relevant_pages": [20, 21]
    },
    {
        "query": "How can organizations prevent phishing attacks?",
        "relevant_pages": [21, 31]
    },
    {
        "query": "How should third-party cloud access be managed?",
        "relevant_pages": [7, 16]
    }
]


TOP_K = 5
DOCUMENT_ID = "case_study_diya"


def calculate_precision_at_k(retrieved_pages, relevant_pages, k):
    if k <= 0:
        return 0.0

    retrieved_top_k = retrieved_pages[:k]
    relevant_set = set(relevant_pages)

    relevant_count = sum(
        1 for page in retrieved_top_k
        if page in relevant_set
    )

    return relevant_count / k


def calculate_recall_at_k(retrieved_pages, relevant_pages, k):
    relevant_set = set(relevant_pages)

    if not relevant_set:
        return 0.0

    retrieved_top_k = set(retrieved_pages[:k])

    relevant_retrieved = len(
        retrieved_top_k.intersection(relevant_set)
    )

    return relevant_retrieved / len(relevant_set)


def calculate_reciprocal_rank(retrieved_pages, relevant_pages):
    relevant_set = set(relevant_pages)

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_set:
            return 1 / rank

    return 0.0


def run_evaluation():
    precision_scores = []
    recall_scores = []
    reciprocal_rank_scores = []

    print("\nRETRIEVAL EVALUATION")
    print("=" * 70)

    for case_number, case in enumerate(EVALUATION_CASES, start=1):
        query = case["query"]
        relevant_pages = case["relevant_pages"]

        results = search_documents(
            query,
            n_results=TOP_K,
            document_id=DOCUMENT_ID
        )

        metadatas = results["metadatas"][0]

        retrieved_pages = [
            metadata.get("page")
            for metadata in metadatas
        ]

        precision = calculate_precision_at_k(
            retrieved_pages,
            relevant_pages,
            TOP_K
        )

        recall = calculate_recall_at_k(
            retrieved_pages,
            relevant_pages,
            TOP_K
        )

        reciprocal_rank = calculate_reciprocal_rank(
            retrieved_pages,
            relevant_pages
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        reciprocal_rank_scores.append(reciprocal_rank)

        relevant_set = set(relevant_pages)

        print("\n" + "-" * 70)
        print(f"QUERY {case_number}: {query}")
        print("Relevant pages:", sorted(relevant_set))
        print("Retrieved pages:", retrieved_pages)

        for rank, page in enumerate(retrieved_pages, start=1):
            status = (
                "RELEVANT"
                if page in relevant_set
                else "NOT RELEVANT"
            )

            print(f"Rank {rank}: Page {page} - {status}")

        print(f"Precision@{TOP_K}: {precision:.2f}")
        print(f"Recall@{TOP_K} (known labels): {recall:.2f}")
        print(f"Reciprocal Rank: {reciprocal_rank:.2f}")

    mean_precision = (
        sum(precision_scores) / len(precision_scores)
    )

    mean_recall = (
        sum(recall_scores) / len(recall_scores)
    )

    mean_reciprocal_rank = (
        sum(reciprocal_rank_scores)
        / len(reciprocal_rank_scores)
    )

    print("\n" + "=" * 70)
    print("FINAL EVALUATION RESULTS")
    print("=" * 70)

    print("Total evaluation queries:", len(EVALUATION_CASES))
    print(f"Mean Precision@{TOP_K}: {mean_precision:.2f}")
    print(f"Mean Recall@{TOP_K} (known labels): {mean_recall:.2f}")
    print(f"Mean Reciprocal Rank: {mean_reciprocal_rank:.2f}")

    print("\nEvaluation notes:")
    print("- Results are based on one 33-page document.")
    print("- Relevance labels are manually assigned.")
    print("- Recall uses the currently known relevant-page labels.")
    print("- Recall may change if additional relevant pages are discovered.")
    print("- These results are benchmark measurements, not production guarantees.")


if __name__ == "__main__":
    run_evaluation()
