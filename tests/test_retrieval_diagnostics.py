
from rag.retriever import (
    calculate_bm25_scores,
    search_documents
)

from rag.embedding_generator import generate_embeddings
from rag.vector_store import collection


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

DIAGNOSTIC_QUERIES = [
    "How should organizations manage cryptographic keys?",
    "What are the steps in incident response?",
    "What are ISO 27001 and SOC 2?",
    "How does security governance improve cloud security?",
    "How can organizations prevent phishing attacks?",
    "How should third-party cloud access be managed?"
]


def get_page(metadata):
    return metadata.get("page", "Unknown")


def inspect_semantic_search(query):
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

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    ranked_results = []

    for record_id, document, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances
    ):
        ranked_results.append({
            "id": record_id,
            "page": get_page(metadata),
            "distance": distance,
            "document": document
        })

    return ranked_results


def inspect_bm25_search(query):
    records = collection.get(
        where={
            "document_id": DOCUMENT_ID
        },
        include=[
            "documents",
            "metadatas"
        ]
    )

    ids = records["ids"]
    documents = records["documents"]
    metadatas = records["metadatas"]

    scores = calculate_bm25_scores(
        query,
        documents
    )

    ranked_results = []

    for record_id, document, metadata, score in zip(
        ids,
        documents,
        metadatas,
        scores
    ):
        if score <= 0:
            continue

        ranked_results.append({
            "id": record_id,
            "page": get_page(metadata),
            "score": score,
            "document": document
        })

    ranked_results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return ranked_results[:TOP_K]


def inspect_hybrid_search(query):
    results = search_documents(
        query,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    ranked_results = []

    for document, metadata in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):
        ranked_results.append({
            "page": get_page(metadata),
            "document": document
        })

    return ranked_results


def print_results(title, results, score_name=None):
    print("\n" + title)
    print("-" * 65)

    if not results:
        print("No results found.")
        return

    for rank, result in enumerate(results, start=1):
        page = result["page"]

        if score_name:
            score = result.get(score_name, 0)

            print(
                f"Rank {rank}: Page {page} | "
                f"{score_name}: {score:.4f}"
            )
        else:
            print(
                f"Rank {rank}: Page {page}"
            )


def run_diagnostics():
    if collection.count() == 0:
        print("ERROR: ChromaDB collection is empty.")
        return

    print("\nRETRIEVAL METHOD COMPARISON")
    print("=" * 75)

    for query_number, query in enumerate(
        DIAGNOSTIC_QUERIES,
        start=1
    ):
        print("\n" + "=" * 75)
        print(f"QUERY {query_number}: {query}")
        print("=" * 75)

        semantic_results = inspect_semantic_search(query)
        bm25_results = inspect_bm25_search(query)
        hybrid_results = inspect_hybrid_search(query)

        print_results(
            "1. SEMANTIC SEARCH",
            semantic_results,
            "distance"
        )

        print_results(
            "2. BM25 KEYWORD SEARCH",
            bm25_results,
            "score"
        )

        print_results(
            "3. HYBRID SEARCH (RRF)",
            hybrid_results
        )

    print("\n" + "=" * 75)
    print("DIAGNOSTIC COMPARISON COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    run_diagnostics()
