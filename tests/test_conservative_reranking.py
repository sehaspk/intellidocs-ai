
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

RRF_K = 60

CONFIGURATIONS = {
    "Baseline priority (2:1)": (2.0, 1.0),
    "Balanced (1:1)": (1.0, 1.0),
    "Reranker priority (1:2)": (1.0, 2.0)
}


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

def get_semantic_results(query):
    query_embedding = generate_embeddings(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K,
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

def get_keyword_results(query, records):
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

    return ranked_results[:TOP_K]


# --------------------------------------------------
# BASELINE RRF
# --------------------------------------------------

def reciprocal_rank_fusion(
    semantic_results,
    keyword_results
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

    return sorted(
        scores,
        key=scores.get,
        reverse=True
    )[:TOP_K]


# --------------------------------------------------
# CROSS-ENCODER RANKING
# --------------------------------------------------

def get_cross_encoder_ranking(
    query,
    baseline_ids,
    records_by_id,
    model
):
    pairs = [
        [
            query,
            records_by_id[record_id]["document"]
        ]
        for record_id in baseline_ids
    ]

    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    ranked_results = sorted(
        zip(baseline_ids, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        record_id
        for record_id, score in ranked_results
    ]


# --------------------------------------------------
# CONSERVATIVE RANK FUSION
# --------------------------------------------------

def weighted_rank_fusion(
    baseline_ids,
    cross_encoder_ids,
    baseline_weight,
    reranker_weight
):
    scores = defaultdict(float)

    for rank, record_id in enumerate(
        baseline_ids,
        start=1
    ):
        scores[record_id] += (
            baseline_weight / (RRF_K + rank)
        )

    for rank, record_id in enumerate(
        cross_encoder_ids,
        start=1
    ):
        scores[record_id] += (
            reranker_weight / (RRF_K + rank)
        )

    return sorted(
        scores,
        key=scores.get,
        reverse=True
    )[:TOP_K]


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(pages, relevant_pages):
    return {
        "precision": calculate_precision_at_k(
            pages,
            relevant_pages,
            TOP_K
        ),
        "recall": calculate_recall_at_k(
            pages,
            relevant_pages,
            TOP_K
        ),
        "mrr": calculate_reciprocal_rank(
            pages,
            relevant_pages
        )
    }


def mean(values):
    return sum(values) / len(values)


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

    print("\nCONSERVATIVE RERANKING EXPERIMENT")
    print("=" * 80)
    print("Document:", DOCUMENT_ID)
    print("Total chunks:", len(records))
    print("Evaluation queries:", len(EVALUATION_CASES))

    print("\nLoading cross-encoder:", MODEL_NAME)

    model = CrossEncoder(
        MODEL_NAME,
        device="cpu"
    )

    print("Cross-encoder loaded successfully.")

    configurations = {
        "Baseline RRF": [],
        "Cross-encoder only": []
    }

    for name in CONFIGURATIONS:
        configurations[name] = []

    # --------------------------------------------------
    # EVALUATE QUERIES
    # --------------------------------------------------

    for case in EVALUATION_CASES:
        query = case["query"]
        relevant_pages = case["relevant_pages"]

        semantic_results = get_semantic_results(query)

        keyword_results = get_keyword_results(
            query,
            records
        )

        baseline_ids = reciprocal_rank_fusion(
            semantic_results,
            keyword_results
        )

        cross_encoder_ids = get_cross_encoder_ranking(
            query,
            baseline_ids,
            records_by_id,
            model
        )

        baseline_pages = [
            records_by_id[record_id]["metadata"].get("page")
            for record_id in baseline_ids
        ]

        cross_encoder_pages = [
            records_by_id[record_id]["metadata"].get("page")
            for record_id in cross_encoder_ids
        ]

        baseline_metrics = calculate_metrics(
            baseline_pages,
            relevant_pages
        )

        cross_metrics = calculate_metrics(
            cross_encoder_pages,
            relevant_pages
        )

        configurations["Baseline RRF"].append(
            baseline_metrics
        )

        configurations["Cross-encoder only"].append(
            cross_metrics
        )

        print("\n" + "-" * 80)
        print("QUERY:", query)
        print("Relevant pages:", relevant_pages)

        print("\nBaseline:", baseline_pages)
        print("Cross-encoder:", cross_encoder_pages)

        for name, weights in CONFIGURATIONS.items():
            baseline_weight, reranker_weight = weights

            fused_ids = weighted_rank_fusion(
                baseline_ids,
                cross_encoder_ids,
                baseline_weight,
                reranker_weight
            )

            fused_pages = [
                records_by_id[record_id]["metadata"].get("page")
                for record_id in fused_ids
            ]

            metrics = calculate_metrics(
                fused_pages,
                relevant_pages
            )

            configurations[name].append(metrics)

            print(
                f"\n{name}: {fused_pages}"
            )

            print(
                f"Precision: {metrics['precision']:.2f} | "
                f"Recall: {metrics['recall']:.2f} | "
                f"MRR: {metrics['mrr']:.2f}"
            )

    # --------------------------------------------------
    # FINAL COMPARISON
    # --------------------------------------------------

    print("\n" + "=" * 80)
    print("FINAL CONSERVATIVE RERANKING COMPARISON")
    print("=" * 80)

    print(
        f"{'Configuration':<30}"
        f"{'Precision@5':<15}"
        f"{'Recall@5':<12}"
        f"{'MRR':<10}"
    )

    print("-" * 70)

    for name, results in configurations.items():
        precision = mean([
            result["precision"]
            for result in results
        ])

        recall = mean([
            result["recall"]
            for result in results
        ])

        mrr = mean([
            result["mrr"]
            for result in results
        ])

        print(
            f"{name:<30}"
            f"{precision:<15.2f}"
            f"{recall:<12.2f}"
            f"{mrr:<10.2f}"
        )

    print("\nEXPERIMENT COMPLETED")
    print("Production retrieval code was not modified.")


if __name__ == "__main__":
    main()
