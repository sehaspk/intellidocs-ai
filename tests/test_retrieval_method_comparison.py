
from rag.retriever import (
    calculate_bm25_scores,
    reciprocal_rank_fusion,
    RRF_K,
)

from rag.embedding_generator import generate_embeddings
from rag.vector_store import collection


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

QUERIES = [
    "What are the steps in incident response?",
    "How can organizations prevent phishing attacks?",
    "What are ISO 27001 and SOC 2?",
    "How does security governance improve cloud security?",
]


def get_document_records():
    """Load only records belonging to our evaluation document."""

    data = collection.get(
        include=["documents", "metadatas"]
    )

    records = []

    ids = data.get("ids") or []
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        if metadata.get("document_id") != DOCUMENT_ID:
            continue

        if not document:
            continue

        records.append({
            "id": ids[index],
            "document": document,
            "metadata": metadata
        })

    return records


def print_ranking(title, results, score_key=None):
    print("\n" + "-" * 85)
    print(title)
    print("-" * 85)

    if not results:
        print("No results found.")
        return

    for rank, record in enumerate(results[:TOP_K], start=1):

        metadata = record.get("metadata") or {}

        page = metadata.get("page", "Unknown")

        score = (
            record.get(score_key)
            if score_key
            else None
        )

        print(
            f"\nRank: {rank} | Page: {page}"
            + (
                f" | {score_key}: {score}"
                if score is not None
                else ""
            )
        )

        print("Passage:")
        print(record["document"][:450])


def analyze_query(query, records):
    print("\n\n" + "=" * 90)
    print(f"QUERY: {query}")
    print("=" * 90)

    # --------------------------------------------------
    # 1. SEMANTIC SEARCH
    # --------------------------------------------------

    query_embedding = generate_embeddings(
        [query]
    ).tolist()

    semantic_data = collection.query(
        query_embeddings=query_embedding,
        n_results=min(TOP_K, len(records)),
        where={"document_id": DOCUMENT_ID},
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    semantic_ids = semantic_data["ids"][0]
    semantic_documents = semantic_data["documents"][0]
    semantic_metadatas = semantic_data["metadatas"][0]
    semantic_distances = semantic_data["distances"][0]

    semantic_results = []

    for index, record_id in enumerate(semantic_ids):

        semantic_results.append({
            "id": record_id,
            "document": semantic_documents[index],
            "metadata": semantic_metadatas[index],
            "semantic_distance": semantic_distances[index]
        })

    print_ranking(
        "A. SEMANTIC SEARCH",
        semantic_results,
        "semantic_distance"
    )

    # --------------------------------------------------
    # 2. BM25 SEARCH
    # --------------------------------------------------

    documents = [
        record["document"]
        for record in records
    ]

    scores = calculate_bm25_scores(
        query,
        documents
    )

    keyword_results = []

    for index, score in enumerate(scores):

        if score <= 0:
            continue

        record = records[index]

        keyword_results.append({
            "id": record["id"],
            "document": record["document"],
            "metadata": record["metadata"],
            "bm25_score": score
        })

    keyword_results.sort(
        key=lambda item: item["bm25_score"],
        reverse=True
    )

    keyword_results = keyword_results[:TOP_K]

    print_ranking(
        "B. BM25 KEYWORD SEARCH",
        keyword_results,
        "bm25_score"
    )

    # --------------------------------------------------
    # 3. HYBRID RRF
    # --------------------------------------------------

    hybrid_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )

    print_ranking(
        "C. HYBRID RRF SEARCH",
        hybrid_results,
        "rrf_score"
    )

    # --------------------------------------------------
    # 4. COMPARISON SUMMARY
    # --------------------------------------------------

    semantic_pages = [
        item["metadata"].get("page")
        for item in semantic_results
    ]

    keyword_pages = [
        item["metadata"].get("page")
        for item in keyword_results
    ]

    hybrid_pages = [
        item["metadata"].get("page")
        for item in hybrid_results[:TOP_K]
    ]

    print("\n" + "-" * 85)
    print("PAGE RANKING COMPARISON")
    print("-" * 85)

    print("Semantic pages:", semantic_pages)
    print("BM25 pages:    ", keyword_pages)
    print("Hybrid pages:  ", hybrid_pages)


def main():
    print("\nRETRIEVAL METHOD COMPARISON")
    print("=" * 90)
    print("Document:", DOCUMENT_ID)
    print("Queries:", len(QUERIES))
    print("Candidate limit:", TOP_K)
    print("RRF constant:", RRF_K)

    records = get_document_records()

    print("Total document chunks:", len(records))

    if not records:
        print("No document records found.")
        return

    for query in QUERIES:
        analyze_query(query, records)

    print("\n" + "=" * 90)
    print("RETRIEVAL METHOD COMPARISON COMPLETED")
    print("Production retrieval code was not modified.")


if __name__ == "__main__":
    main()
