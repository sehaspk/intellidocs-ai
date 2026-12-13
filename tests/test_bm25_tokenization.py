
import re
import math
from collections import Counter

from rag.vector_store import collection
from rag.retriever import tokenize, RRF_K
from rag.embedding_generator import generate_embeddings

from tests.test_retrieval_evaluation import (
    EVALUATION_CASES,
    DOCUMENT_ID,
    TOP_K,
)


CANDIDATE_LIMIT = 5

# Preserve important technical expressions.
TECHNICAL_TERMS = {
    "iam": ["iam", "identity", "access", "management"],
    "mfa": ["mfa", "multi", "factor", "authentication"],
    "soc 2": ["soc", "2"],
    "iso 27001": ["iso", "27001"],
    "ddos": ["ddos", "denial", "service"],
    "cloudtrail": ["cloudtrail"],
}


def original_tokenize(text):
    return tokenize(text)


def technical_tokenize(text):
    text = (text or "").lower()

    text = re.sub(
        r"\biso[\s-]*27001\b",
        "iso 27001",
        text
    )

    text = re.sub(
        r"\bsoc[\s-]*2\b",
        "soc 2",
        text
    )

    text = re.sub(
        r"\bmulti[\s-]*factor\b",
        "multi factor",
        text
    )

    text = re.sub(
        r"\bdenial[\s-]*of[\s-]*service\b",
        "denial of service",
        text
    )

    tokens = re.findall(
        r"\b[a-zA-Z0-9_]+\b",
        text
    )

    expanded_tokens = []

    for token in tokens:
        expanded_tokens.append(token)

        if token == "iam":
            expanded_tokens.extend(["identity", "access", "management"])

        elif token == "mfa":
            expanded_tokens.extend(["multi", "factor", "authentication"])

        elif token == "ddos":
            expanded_tokens.extend(["denial", "service"])

    return expanded_tokens


def get_records():
    results = collection.get(
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas"]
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


def bm25_search(query, records, tokenizer):
    query_tokens = tokenizer(query)

    document_tokens = [
        tokenizer(record["document"])
        for record in records
    ]

    total_docs = len(records)

    frequencies = Counter()

    for tokens in document_tokens:
        frequencies.update(set(tokens))

    average_length = (
        sum(len(tokens) for tokens in document_tokens)
        / total_docs
    )

    scores = []

    for index, tokens in enumerate(document_tokens):
        term_counts = Counter(tokens)
        document_length = len(tokens)
        score = 0.0

        for term in query_tokens:
            frequency = term_counts[term]

            if frequency == 0:
                continue

            df = frequencies[term]

            idf = math.log(
                1 + (
                    total_docs - df + 0.5
                ) / (df + 0.5)
            )

            denominator = frequency + 1.5 * (
                1 - 0.75
                + 0.75 * document_length / average_length
            )

            score += (
                idf
                * frequency
                * 2.5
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


def semantic_search(query):
    embedding = generate_embeddings([query])

    results = collection.query(
        query_embeddings=embedding,
        n_results=CANDIDATE_LIMIT,
        where={"document_id": DOCUMENT_ID},
        include=["metadatas"]
    )

    return results["ids"][0]


def fuse_results(semantic_ids, keyword_ids):
    scores = {}

    for rank, record_id in enumerate(semantic_ids, 1):
        scores[record_id] = (
            scores.get(record_id, 0)
            + 1 / (RRF_K + rank)
        )

    for rank, record_id in enumerate(keyword_ids, 1):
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


def calculate_metrics(pages, relevant_pages):
    relevant = set(relevant_pages)

    correct = sum(
        page in relevant
        for page in pages
    )

    precision = correct / TOP_K
    recall = correct / len(relevant)

    mrr = 0.0

    for rank, page in enumerate(pages, 1):
        if page in relevant:
            mrr = 1 / rank
            break

    return precision, recall, mrr


def evaluate(records, tokenizer, title):
    totals = [0.0, 0.0, 0.0]

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    metadata_by_id = {
        record["id"]: record["metadata"]
        for record in records
    }

    for case in EVALUATION_CASES:
        query = case["query"]
        relevant_pages = case["relevant_pages"]

        semantic_ids = semantic_search(query)

        keyword_ids = bm25_search(
            query,
            records,
            tokenizer
        )

        fused_ids = fuse_results(
            semantic_ids,
            keyword_ids
        )

        pages = [
            metadata_by_id[record_id]["page"]
            for record_id in fused_ids
        ]

        precision, recall, mrr = calculate_metrics(
            pages,
            relevant_pages
        )

        totals[0] += precision
        totals[1] += recall
        totals[2] += mrr

        print("-" * 70)
        print(f"QUERY: {query}")
        print(f"Retrieved pages: {pages}")
        print(
            f"Precision: {precision:.2f} | "
            f"Recall: {recall:.2f} | "
            f"MRR: {mrr:.2f}"
        )

    count = len(EVALUATION_CASES)

    return tuple(value / count for value in totals)


def main():
    print("\nBM25 TOKENIZATION EXPERIMENT")
    print("=" * 80)

    print(f"Document: {DOCUMENT_ID}")
    print(f"Evaluation queries: {len(EVALUATION_CASES)}")

    records = get_records()

    print(f"Total chunks: {len(records)}")

    original = evaluate(
        records,
        original_tokenize,
        "EXPERIMENT A: ORIGINAL TOKENIZATION"
    )

    optimized = evaluate(
        records,
        technical_tokenize,
        "EXPERIMENT B: TECHNICAL-AWARE TOKENIZATION"
    )

    print("\n" + "=" * 80)
    print("FINAL TOKENIZATION COMPARISON")
    print("=" * 80)

    print(
        f"{'Configuration':<32}"
        f"{'Precision@5':<16}"
        f"{'Recall@5':<14}"
        f"{'MRR':<10}"
    )

    print("-" * 72)

    print(
        f"{'Original':<32}"
        f"{original[0]:<16.2f}"
        f"{original[1]:<14.2f}"
        f"{original[2]:<10.2f}"
    )

    print(
        f"{'Technical-aware':<32}"
        f"{optimized[0]:<16.2f}"
        f"{optimized[1]:<14.2f}"
        f"{optimized[2]:<10.2f}"
    )

    print("\nEXPERIMENT COMPLETED")
    print("Production retrieval code was not modified.")


if __name__ == "__main__":
    main()
