
from collections import defaultdict

from rag.retriever import (
    calculate_bm25_scores,
    reciprocal_rank_fusion
)

from rag.embedding_generator import generate_embeddings
from rag.vector_store import collection

from tests.test_retrieval_evaluation import (
    EVALUATION_CASES,
    TOP_K,
    DOCUMENT_ID,
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_reciprocal_rank
)


# Experiment configurations.
# These weights affect only the experiment, not production retrieval.

RRF_CONFIGURATIONS = {
    "Equal (1.0 : 1.0)": (1.0, 1.0),
    "Keyword Boost (1.0 : 1.5)": (1.0, 1.5),
    "Semantic Boost (1.5 : 1.0)": (1.5, 1.0)
}

RRF_K = 60


def get_document_records():
    records = collection.get(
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
            records["ids"],
            records["documents"],
            records["metadatas"]
        )
    ]


def get_semantic_results(query, records):
    query_embedding = generate_embeddings(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(TOP_K, len(records)),
        where={
            "document_id": DOCUMENT_ID
        },
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    ranked_results = []

    for record_id in results["ids"][0]:
        ranked_results.append({
            "id": record_id
        })

    return ranked_results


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


def weighted_reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    semantic_weight,
    keyword_weight
):
    scores = defaultdict(float)

    for rank, result in enumerate(
        semantic_results,
        start=1
    ):
        scores[result["id"]] += (
            semantic_weight / (RRF_K + rank)
        )

    for rank, result in enumerate(
        keyword_results,
        start=1
    ):
        scores[result["id"]] += (
            keyword_weight / (RRF_K + rank)
        )

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return ranked_ids[:TOP_K]


def evaluate_configuration(configuration_name, weights, records):
    semantic_weight, keyword_weight = weights

    precision_scores = []
    recall_scores = []
    reciprocal_rank_scores = []

    print("\n" + "=" * 75)
    print("CONFIGURATION:", configuration_name)
    print(
        f"Semantic weight: {semantic_weight} | "
        f"Keyword weight: {keyword_weight}"
    )
    print("=" * 75)

    for case in EVALUATION_CASES:
        query = case["query"]
        relevant_pages = case["relevant_pages"]

        semantic_results = get_semantic_results(
            query,
            records
        )

        keyword_results = get_keyword_results(
            query,
            records
        )

        ranked_ids = weighted_reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            semantic_weight,
            keyword_weight
        )

        records_by_id = {
            record["id"]: record
            for record in records
        }

        retrieved_pages = [
            records_by_id[record_id]["metadata"].get("page")
            for record_id in ranked_ids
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

        print(
            f"\n{query}\n"
            f"Retrieved: {retrieved_pages}\n"
            f"Precision: {precision:.2f} | "
            f"Recall: {recall:.2f} | "
            f"MRR: {reciprocal_rank:.2f}"
        )

    mean_precision = sum(precision_scores) / len(precision_scores)
    mean_recall = sum(recall_scores) / len(recall_scores)

    mean_mrr = (
        sum(reciprocal_rank_scores)
        / len(reciprocal_rank_scores)
    )

    return {
        "configuration": configuration_name,
        "precision": mean_precision,
        "recall": mean_recall,
        "mrr": mean_mrr
    }


def run_experiment():
    records = get_document_records()

    if not records:
        print("ERROR: No document records found.")
        return

    print("\nWEIGHTED RRF EXPERIMENT")
    print("=" * 75)
    print("Document:", DOCUMENT_ID)
    print("Total document chunks:", len(records))
    print("Evaluation queries:", len(EVALUATION_CASES))
    print("Top K:", TOP_K)

    results = []

    for configuration_name, weights in RRF_CONFIGURATIONS.items():
        result = evaluate_configuration(
            configuration_name,
            weights,
            records
        )

        results.append(result)

    print("\n" + "=" * 75)
    print("FINAL CONFIGURATION COMPARISON")
    print("=" * 75)

    print(
        f"{'Configuration':<30}"
        f"{'Precision@5':<15}"
        f"{'Recall@5':<12}"
        f"{'MRR':<10}"
    )

    print("-" * 75)

    for result in results:
        print(
            f"{result['configuration']:<30}"
            f"{result['precision']:<15.2f}"
            f"{result['recall']:<12.2f}"
            f"{result['mrr']:<10.2f}"
        )

    print("\nEXPERIMENT COMPLETED")
    print("Production retriever was not modified.")


if __name__ == "__main__":
    run_experiment()
