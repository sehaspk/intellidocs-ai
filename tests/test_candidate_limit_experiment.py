
import math
from collections import Counter

from rag.embedding_generator import generate_embeddings
from rag.vector_store import collection

from tests.test_retrieval_evaluation import (
    EVALUATION_CASES,
    DOCUMENT_ID,
    TOP_K,
)

from rag.retriever import (
    tokenize,
    normalize_text,
    RRF_K,
)


CANDIDATE_LIMITS = [5, 10, 15, 20]


def get_document_records():
    results = collection.get(
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas"]
    )

    return list(zip(
        results["documents"],
        results["metadatas"]
    ))


def calculate_bm25(query, records, limit):
    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    documents = [record[0] for record in records]
    total_docs = len(documents)

    tokenized_docs = [
        tokenize(document)
        for document in documents
    ]

    document_frequencies = Counter()

    for tokens in tokenized_docs:
        document_frequencies.update(set(tokens))

    average_length = (
        sum(len(tokens) for tokens in tokenized_docs)
        / total_docs
        if total_docs else 0
    )

    scores = []

    for index, tokens in enumerate(tokenized_docs):
        frequencies = Counter(tokens)
        document_length = len(tokens)
        score = 0.0

        for term in query_tokens:
            frequency = frequencies[term]

            if frequency == 0:
                continue

            df = document_frequencies[term]

            idf = math.log(
                1 + (
                    total_docs - df + 0.5
                ) / (df + 0.5)
            )

            denominator = frequency + 1.5 * (
                1 - 0.75
                + 0.75 * document_length / average_length
                if average_length else 1
            )

            score += (
                idf * frequency * (1.5 + 1)
                / denominator
            )

        if score > 0:
            scores.append((index, score))

    scores.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return [
        index for index, score in scores[:limit]
    ]


def calculate_semantic(query, records, limit):
    query_embedding = generate_embeddings([query])

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=limit,
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas", "distances"]
    )

    ids = results["ids"][0]

    return [
        record_id
        for record_id in ids
    ]


def reciprocal_rank_fusion(
    semantic_ids,
    keyword_ids,
    limit
):
    scores = {}

    for rank, record_id in enumerate(
        semantic_ids, start=1
    ):
        scores[record_id] = (
            scores.get(record_id, 0)
            + 1 / (RRF_K + rank)
        )

    for rank, record_id in enumerate(
        keyword_ids, start=1
    ):
        scores[record_id] = (
            scores.get(record_id, 0)
            + 1 / (RRF_K + rank)
        )

    return [
        record_id
        for record_id, score in sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )[:limit]
    ]


def calculate_metrics(
    retrieved_pages,
    relevant_pages
):
    relevant = set(relevant_pages)

    relevant_retrieved = sum(
        page in relevant
        for page in retrieved_pages
    )

    precision = relevant_retrieved / TOP_K
    recall = (
        relevant_retrieved / len(relevant)
        if relevant else 0
    )

    reciprocal_rank = 0.0

    for rank, page in enumerate(
        retrieved_pages, start=1
    ):
        if page in relevant:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank


def evaluate_configuration(records, candidate_limit):
    totals = {
        "precision": 0.0,
        "recall": 0.0,
        "mrr": 0.0,
    }

    print("\n" + "=" * 80)
    print(f"CANDIDATE LIMIT: {candidate_limit}")
    print("=" * 80)

    for case in EVALUATION_CASES:
        query = case["query"]
        relevant_pages = case["relevant_pages"]

        semantic_results = calculate_semantic(
            query,
            records,
            candidate_limit
        )

        keyword_indexes = calculate_bm25(
            query,
            records,
            candidate_limit
        )

        # Convert keyword indexes into Chroma record IDs.
        all_data = collection.get(
            where={"document_id": DOCUMENT_ID},
            include=["metadatas"]
        )

        keyword_ids = [
            all_data["ids"][index]
            for index in keyword_indexes
        ]

        fused_ids = reciprocal_rank_fusion(
            semantic_results,
            keyword_ids,
            TOP_K
        )

        # Map retrieved IDs to page numbers.
        metadata_by_id = dict(zip(
            all_data["ids"],
            all_data["metadatas"]
        ))

        retrieved_pages = [
            metadata_by_id[record_id]["page"]
            for record_id in fused_ids
            if record_id in metadata_by_id
        ]

        precision, recall, mrr = calculate_metrics(
            retrieved_pages,
            relevant_pages
        )

        totals["precision"] += precision
        totals["recall"] += recall
        totals["mrr"] += mrr

        print("-" * 70)
        print(f"QUERY: {query}")
        print(f"Relevant pages: {relevant_pages}")
        print(f"Retrieved pages: {retrieved_pages}")
        print(
            f"Precision: {precision:.2f} | "
            f"Recall: {recall:.2f} | "
            f"MRR: {mrr:.2f}"
        )

    count = len(EVALUATION_CASES)

    return {
        metric: value / count
        for metric, value in totals.items()
    }


def main():
    print("\nCANDIDATE LIMIT EXPERIMENT")
    print("=" * 80)

    print(f"Document: {DOCUMENT_ID}")
    print(f"Evaluation queries: {len(EVALUATION_CASES)}")

    records = get_document_records()

    print(f"Total chunks: {len(records)}")

    results = {}

    for limit in CANDIDATE_LIMITS:
        results[limit] = evaluate_configuration(
            records,
            limit
        )

    print("\n" + "=" * 80)
    print("FINAL CANDIDATE LIMIT COMPARISON")
    print("=" * 80)

    print(
        f"{'Limit':<15}"
        f"{'Precision@5':<18}"
        f"{'Recall@5':<15}"
        f"{'MRR':<12}"
    )

    print("-" * 60)

    for limit, metrics in results.items():
        print(
            f"{limit:<15}"
            f"{metrics['precision']:<18.2f}"
            f"{metrics['recall']:<15.2f}"
            f"{metrics['mrr']:<12.2f}"
        )

    print("\nEXPERIMENT COMPLETED")
    print("Production retrieval code was not modified.")


if __name__ == "__main__":
    main()
