
from collections import defaultdict

from sentence_transformers import CrossEncoder

from rag.embedding_generator import generate_embeddings
from rag.retriever import calculate_bm25_scores
from rag.vector_store import collection

from tests.test_retrieval_evaluation import (
    EVALUATION_CASES,
    TOP_K,
    DOCUMENT_ID,
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_reciprocal_rank
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

SEMANTIC_CANDIDATE_K = 20
KEYWORD_CANDIDATE_K = 20

EXPANDED_CANDIDATE_K = 30

RRF_K = 60


# --------------------------------------------------
# LOAD DOCUMENT RECORDS
# --------------------------------------------------

def get_document_records():
    results = collection.get(
        where={
            "document_id": DOCUMENT_ID
        },
        include=[
            "documents",
            "metadatas"
        ]
    )

    return [
        {
            "id": record_id,
            "document": document,
            "metadata": metadata
        }
        for record_id, document, metadata in zip(
            results["ids"],
            results["documents"],
            results["metadatas"]
        )
    ]


# --------------------------------------------------
# SEMANTIC RETRIEVAL
# --------------------------------------------------

def get_semantic_results(query, limit):
    query_embedding = generate_embeddings(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=limit,
        where={
            "document_id": DOCUMENT_ID
        },
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    return [
        {"id": record_id}
        for record_id in results["ids"][0]
    ]


# --------------------------------------------------
# KEYWORD RETRIEVAL
# --------------------------------------------------

def get_keyword_results(query, records, limit):
    documents = [
        record["document"]
        for record in records
    ]

    scores = calculate_bm25_scores(
        query,
        documents
    )

    ranked_results = []

    for record, score in zip(records, scores):
        if score <= 0:
            continue

        ranked_results.append({
            "id": record["id"],
            "score": score
        })

    ranked_results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return ranked_results[:limit]


# --------------------------------------------------
# RECIPROCAL RANK FUSION
# --------------------------------------------------

def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    limit
):
    scores = defaultdict(float)

    for rank, result in enumerate(
        semantic_results,
        start=1
    ):
        scores[result["id"]] += 1 / (RRF_K + rank)

    for rank, result in enumerate(
        keyword_results,
        start=1
    ):
        scores[result["id"]] += 1 / (RRF_K + rank)

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return ranked_ids[:limit]


# --------------------------------------------------
# RETRIEVAL CANDIDATES
# --------------------------------------------------

def get_candidates(query, records):
    semantic_results = get_semantic_results(
        query,
        SEMANTIC_CANDIDATE_K
    )

    keyword_results = get_keyword_results(
        query,
        records,
        KEYWORD_CANDIDATE_K
    )

    # Current baseline: top 5 from each retrieval method.
    baseline_semantic = semantic_results[:TOP_K]
    baseline_keyword = keyword_results[:TOP_K]

    baseline_candidates = reciprocal_rank_fusion(
        baseline_semantic,
        baseline_keyword,
        TOP_K
    )

    # Expanded candidate pool: top 20 from each method.
    expanded_candidates = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        EXPANDED_CANDIDATE_K
    )

    return baseline_candidates, expanded_candidates


# --------------------------------------------------
# CROSS-ENCODER RERANKING
# --------------------------------------------------

def rerank_candidates(query, candidate_ids, records_by_id, model):
    candidate_records = [
        records_by_id[record_id]
        for record_id in candidate_ids
    ]

    pairs = [
        [query, record["document"]]
        for record in candidate_records
    ]

    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    ranked_results = sorted(
        zip(candidate_ids, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return ranked_results


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(retrieved_pages, relevant_pages):
    return {
        "precision": calculate_precision_at_k(
            retrieved_pages,
            relevant_pages,
            TOP_K
        ),
        "recall": calculate_recall_at_k(
            retrieved_pages,
            relevant_pages,
            TOP_K
        ),
        "mrr": calculate_reciprocal_rank(
            retrieved_pages,
            relevant_pages
        )
    }


def calculate_candidate_recall(candidate_pages, relevant_pages):
    relevant_found = sum(
        1
        for page in set(relevant_pages)
        if page in candidate_pages
    )

    return relevant_found / len(set(relevant_pages))


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():
    records = get_document_records()

    if not records:
        print("ERROR: No document records found.")
        return

    records_by_id = {
        record["id"]: record
        for record in records
    }

    print("\nRERANKER DIAGNOSTIC EXPERIMENT")
    print("=" * 85)
    print("Document:", DOCUMENT_ID)
    print("Total chunks:", len(records))
    print("Evaluation queries:", len(EVALUATION_CASES))

    print("\nLoading cross-encoder:", MODEL_NAME)

    model = CrossEncoder(
        MODEL_NAME,
        device="cpu"
    )

    print("Cross-encoder loaded successfully.")

    metric_groups = {
        "Baseline RRF": [],
        "Rerank baseline top 5": [],
        "Rerank expanded top 30": []
    }

    candidate_recall_scores = []

    # --------------------------------------------------
    # EVALUATE EACH QUERY
    # --------------------------------------------------

    for case in EVALUATION_CASES:
        query = case["query"]
        relevant_pages = case["relevant_pages"]

        baseline_ids, expanded_ids = get_candidates(
            query,
            records
        )

        baseline_pages = [
            records_by_id[record_id]["metadata"].get("page")
            for record_id in baseline_ids
        ]

        expanded_pages = [
            records_by_id[record_id]["metadata"].get("page")
            for record_id in expanded_ids
        ]

        # Rerank the original top 5.
        baseline_reranked = rerank_candidates(
            query,
            baseline_ids,
            records_by_id,
            model
        )

        baseline_reranked_ids = [
            record_id
            for record_id, score in baseline_reranked[:TOP_K]
        ]

        baseline_reranked_pages = [
            records_by_id[record_id]["metadata"].get("page")
            for record_id in baseline_reranked_ids
        ]

        # Rerank the expanded top 30.
        expanded_reranked = rerank_candidates(
            query,
            expanded_ids,
            records_by_id,
            model
        )

        expanded_reranked_ids = [
            record_id
            for record_id, score in expanded_reranked[:TOP_K]
        ]

        expanded_reranked_pages = [
            records_by_id[record_id]["metadata"].get("page")
            for record_id in expanded_reranked_ids
        ]

        # Calculate metrics.
        baseline_metrics = calculate_metrics(
            baseline_pages,
            relevant_pages
        )

        baseline_reranked_metrics = calculate_metrics(
            baseline_reranked_pages,
            relevant_pages
        )

        expanded_reranked_metrics = calculate_metrics(
            expanded_reranked_pages,
            relevant_pages
        )

        candidate_recall = calculate_candidate_recall(
            expanded_pages,
            relevant_pages
        )

        metric_groups["Baseline RRF"].append(
            baseline_metrics
        )

        metric_groups["Rerank baseline top 5"].append(
            baseline_reranked_metrics
        )

        metric_groups["Rerank expanded top 30"].append(
            expanded_reranked_metrics
        )

        candidate_recall_scores.append(candidate_recall)

        print("\n" + "-" * 85)
        print("QUERY:", query)
        print("Relevant pages:", relevant_pages)

        print("\nBaseline RRF:")
        print("Pages:", baseline_pages)
        print(
            f"Precision: {baseline_metrics['precision']:.2f} | "
            f"Recall: {baseline_metrics['recall']:.2f} | "
            f"MRR: {baseline_metrics['mrr']:.2f}"
        )

        print("\nReranked baseline top 5:")
        print("Pages:", baseline_reranked_pages)
        print(
            f"Precision: {baseline_reranked_metrics['precision']:.2f} | "
            f"Recall: {baseline_reranked_metrics['recall']:.2f} | "
            f"MRR: {baseline_reranked_metrics['mrr']:.2f}"
        )

        print("\nReranked expanded top 30:")
        print("Pages:", expanded_reranked_pages)
        print(
            f"Precision: {expanded_reranked_metrics['precision']:.2f} | "
            f"Recall: {expanded_reranked_metrics['recall']:.2f} | "
            f"MRR: {expanded_reranked_metrics['mrr']:.2f}"
        )

        print(
            f"\nCandidate Recall@30: {candidate_recall:.2f}"
        )

        print("\nTop 5 cross-encoder scores (expanded pool):")

        for record_id, score in expanded_reranked[:TOP_K]:
            page = records_by_id[record_id]["metadata"].get("page")

            print(
                f"Page {page}: {float(score):.4f}"
            )

    # --------------------------------------------------
    # FINAL COMPARISON
    # --------------------------------------------------

    def mean_metric(results, metric):
        return sum(
            result[metric]
            for result in results
        ) / len(results)

    print("\n" + "=" * 85)
    print("FINAL DIAGNOSTIC COMPARISON")
    print("=" * 85)

    print(
        f"{'Configuration':<30}"
        f"{'Precision@5':<15}"
        f"{'Recall@5':<12}"
        f"{'MRR':<10}"
    )

    print("-" * 70)

    for name, results in metric_groups.items():
        print(
            f"{name:<30}"
            f"{mean_metric(results, 'precision'):<15.2f}"
            f"{mean_metric(results, 'recall'):<12.2f}"
            f"{mean_metric(results, 'mrr'):<10.2f}"
        )

    print("-" * 70)

    print(
        f"{'Candidate Recall@30':<30}"
        f"{sum(candidate_recall_scores) / len(candidate_recall_scores):.2f}"
    )

    print("\nDIAGNOSTIC EXPERIMENT COMPLETED")
    print("Production retrieval code was not modified.")


if __name__ == "__main__":
    main()
