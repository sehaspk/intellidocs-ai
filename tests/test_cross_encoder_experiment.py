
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
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

BASELINE_RETRIEVAL_K = TOP_K

SEMANTIC_CANDIDATE_K = 20
KEYWORD_CANDIDATE_K = 20

RERANK_CANDIDATE_K = 30

RRF_K = 60


# --------------------------------------------------
# LOAD CROSS-ENCODER
# --------------------------------------------------

def load_reranker():
    print("\nLoading cross-encoder model...")
    print("Model:", MODEL_NAME)

    model = CrossEncoder(
        MODEL_NAME,
        device="cpu"
    )

    print("Cross-encoder loaded successfully.")

    return model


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

    records = []

    for record_id, document, metadata in zip(
        results["ids"],
        results["documents"],
        results["metadatas"]
    ):
        records.append({
            "id": record_id,
            "document": document,
            "metadata": metadata
        })

    return records


# --------------------------------------------------
# SEMANTIC RETRIEVAL
# --------------------------------------------------

def get_semantic_results(query, candidate_k):
    query_embedding = generate_embeddings(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=candidate_k,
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

def get_keyword_results(query, records, candidate_k):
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

    return ranked_results[:candidate_k]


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
# METRIC CALCULATION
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


# --------------------------------------------------
# BASELINE: CURRENT EQUAL-WEIGHT RRF
# --------------------------------------------------

def run_baseline(query, records):
    semantic_results = get_semantic_results(
        query,
        BASELINE_RETRIEVAL_K
    )

    keyword_results = get_keyword_results(
        query,
        records,
        BASELINE_RETRIEVAL_K
    )

    ranked_ids = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        TOP_K
    )

    return ranked_ids


# --------------------------------------------------
# CROSS-ENCODER RERANKING
# --------------------------------------------------

def run_cross_encoder(query, records, model):
    semantic_results = get_semantic_results(
        query,
        SEMANTIC_CANDIDATE_K
    )

    keyword_results = get_keyword_results(
        query,
        records,
        KEYWORD_CANDIDATE_K
    )

    candidate_ids = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        RERANK_CANDIDATE_K
    )

    records_by_id = {
        record["id"]: record
        for record in records
    }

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

    reranked_results = sorted(
        zip(candidate_ids, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        record_id
        for record_id, score in reranked_results[:TOP_K]
    ]


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def run_evaluation(records, model):
    baseline_precision = []
    baseline_recall = []
    baseline_mrr = []

    reranked_precision = []
    reranked_recall = []
    reranked_mrr = []

    records_by_id = {
        record["id"]: record
        for record in records
    }

    print("\nCROSS-ENCODER RETRIEVAL EVALUATION")
    print("=" * 80)

    for case in EVALUATION_CASES:
        query = case["query"]
        relevant_pages = case["relevant_pages"]

        # Existing baseline
        baseline_ids = run_baseline(
            query,
            records
        )

        baseline_pages = [
            records_by_id[record_id]["metadata"].get("page")
            for record_id in baseline_ids
        ]

        baseline_metrics = calculate_metrics(
            baseline_pages,
            relevant_pages
        )

        # New cross-encoder approach
        reranked_ids = run_cross_encoder(
            query,
            records,
            model
        )

        reranked_pages = [
            records_by_id[record_id]["metadata"].get("page")
            for record_id in reranked_ids
        ]

        reranked_metrics = calculate_metrics(
            reranked_pages,
            relevant_pages
        )

        baseline_precision.append(
            baseline_metrics["precision"]
        )
        baseline_recall.append(
            baseline_metrics["recall"]
        )
        baseline_mrr.append(
            baseline_metrics["mrr"]
        )

        reranked_precision.append(
            reranked_metrics["precision"]
        )
        reranked_recall.append(
            reranked_metrics["recall"]
        )
        reranked_mrr.append(
            reranked_metrics["mrr"]
        )

        print("\n" + "-" * 80)
        print("QUERY:", query)
        print("Relevant pages:", relevant_pages)

        print("\nBaseline RRF:")
        print("Retrieved:", baseline_pages)
        print(
            f"Precision: {baseline_metrics['precision']:.2f} | "
            f"Recall: {baseline_metrics['recall']:.2f} | "
            f"MRR: {baseline_metrics['mrr']:.2f}"
        )

        print("\nCross-Encoder:")
        print("Retrieved:", reranked_pages)
        print(
            f"Precision: {reranked_metrics['precision']:.2f} | "
            f"Recall: {reranked_metrics['recall']:.2f} | "
            f"MRR: {reranked_metrics['mrr']:.2f}"
        )

    def mean(values):
        return sum(values) / len(values)

    print("\n" + "=" * 80)
    print("FINAL COMPARISON")
    print("=" * 80)

    print(
        f"{'Metric':<20}"
        f"{'Baseline RRF':<20}"
        f"{'Cross-Encoder':<20}"
    )

    print("-" * 60)

    print(
        f"{'Precision@5':<20}"
        f"{mean(baseline_precision):<20.2f}"
        f"{mean(reranked_precision):<20.2f}"
    )

    print(
        f"{'Recall@5':<20}"
        f"{mean(baseline_recall):<20.2f}"
        f"{mean(reranked_recall):<20.2f}"
    )

    print(
        f"{'MRR':<20}"
        f"{mean(baseline_mrr):<20.2f}"
        f"{mean(reranked_mrr):<20.2f}"
    )

    print("\nEXPERIMENT COMPLETED")
    print("Production retrieval code was not modified.")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    records = get_document_records()

    if not records:
        print("ERROR: No document records found.")
        return

    print("\nCROSS-ENCODER EXPERIMENT")
    print("=" * 80)
    print("Document:", DOCUMENT_ID)
    print("Total chunks:", len(records))
    print("Evaluation queries:", len(EVALUATION_CASES))
    print("Baseline candidate limit:", BASELINE_RETRIEVAL_K)
    print("Semantic candidate limit:", SEMANTIC_CANDIDATE_K)
    print("Keyword candidate limit:", KEYWORD_CANDIDATE_K)
    print("Reranking candidate limit:", RERANK_CANDIDATE_K)

    model = load_reranker()

    run_evaluation(
        records,
        model
    )


if __name__ == "__main__":
    main()
