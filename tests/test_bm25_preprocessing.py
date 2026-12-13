
import math
from collections import Counter

from rag.embedding_generator import generate_embeddings
from rag.vector_store import collection
from rag.retriever import tokenize, RRF_K

from tests.test_retrieval_evaluation import (
    EVALUATION_CASES,
    DOCUMENT_ID,
    TOP_K,
)


CANDIDATE_LIMIT = 5

# Common language words, not technical or domain-specific terms.
STOPWORDS = {
    "a", "an", "the",
    "is", "are", "was", "were",
    "what", "which", "who",
    "how", "why", "when",
    "does", "do", "did",
    "should", "would", "could",
    "can", "will",
    "of", "in", "on", "at",
    "to", "for", "from", "by",
    "with", "and", "or",
    "as", "it", "its",
    "this", "that", "these", "those",
    "be", "been", "being",
    "about", "into", "through",
    "their", "they", "them",
}


def load_document_records():
    results = collection.get(
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas"]
    )

    return [
        {
            "id": record_id,
            "text": document,
            "metadata": metadata,
        }
        for record_id, document, metadata in zip(
            results["ids"],
            results["documents"],
            results["metadatas"],
        )
    ]


def calculate_bm25(
    query,
    records,
    remove_stopwords=False,
):
    query_tokens = tokenize(query)

    if remove_stopwords:
        query_tokens = [
            token
            for token in query_tokens
            if token not in STOPWORDS
        ]

    if not query_tokens:
        query_tokens = tokenize(query)

    total_docs = len(records)

    tokenized_docs = [
        tokenize(record["text"])
        for record in records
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

            length_normalization = (
                1 - 0.75
                + 0.75 * document_length / average_length
                if average_length else 1
            )

            denominator = (
                frequency
                + 1.5 * length_normalization
            )

            score += (
                idf
                * frequency
                * (1.5 + 1)
                / denominator
            )

        if score > 0:
            scores.append((index, score))

    scores.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return [
        records[index]["id"]
        for index, score in scores[:CANDIDATE_LIMIT]
    ]


def calculate_semantic(query):
    query_embedding = generate_embeddings([query])

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=CANDIDATE_LIMIT,
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas", "distances"]
    )

    return results["ids"][0]


def reciprocal_rank_fusion(
    semantic_ids,
    keyword_ids,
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
        )[:TOP_K]
    ]


def calculate_metrics(
    retrieved_pages,
    relevant_pages,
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


def evaluate(records, metadata_by_id, remove_stopwords):
    totals = {
        "precision": 0.0,
        "recall": 0.0,
        "mrr": 0.0,
    }

    for case in EVALUATION_CASES:
        query = case["query"]
        relevant_pages = case["relevant_pages"]

        semantic_ids = calculate_semantic(query)

        keyword_ids = calculate_bm25(
            query,
            records,
            remove_stopwords=remove_stopwords,
        )

        fused_ids = reciprocal_rank_fusion(
            semantic_ids,
            keyword_ids,
        )

        retrieved_pages = [
            metadata_by_id[record_id]["page"]
            for record_id in fused_ids
            if record_id in metadata_by_id
        ]

        precision, recall, mrr = calculate_metrics(
            retrieved_pages,
            relevant_pages,
        )

        totals["precision"] += precision
        totals["recall"] += recall
        totals["mrr"] += mrr

        print("-" * 75)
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
    print("\nBM25 QUERY PREPROCESSING EXPERIMENT")
    print("=" * 80)

    print(f"Document: {DOCUMENT_ID}")
    print(f"Evaluation queries: {len(EVALUATION_CASES)}")

    records = load_document_records()

    metadata_by_id = {
        record["id"]: record["metadata"]
        for record in records
    }

    print(f"Total chunks: {len(records)}")
    print(f"Candidate limit: {CANDIDATE_LIMIT}")

    print("\nEXPERIMENT A: ORIGINAL BM25")
    print("=" * 80)

    baseline = evaluate(
        records,
        metadata_by_id,
        remove_stopwords=False,
    )

    print("\nEXPERIMENT B: STOPWORD-AWARE BM25")
    print("=" * 80)

    optimized = evaluate(
        records,
        metadata_by_id,
        remove_stopwords=True,
    )

    print("\n" + "=" * 80)
    print("FINAL BM25 PREPROCESSING COMPARISON")
    print("=" * 80)

    print(
        f"{'Configuration':<28}"
        f"{'Precision@5':<17}"
        f"{'Recall@5':<15}"
        f"{'MRR':<10}"
    )

    print("-" * 70)

    for name, metrics in [
        ("Original BM25", baseline),
        ("Stopword-aware BM25", optimized),
    ]:
        print(
            f"{name:<28}"
            f"{metrics['precision']:<17.2f}"
            f"{metrics['recall']:<15.2f}"
            f"{metrics['mrr']:<10.2f}"
        )

    print("\nEXPERIMENT COMPLETED")
    print("Production retrieval code was not modified.")


if __name__ == "__main__":
    main()
