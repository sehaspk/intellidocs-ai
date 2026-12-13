
from rag.retriever import search_documents


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

FAILURE_QUERIES = [
    "What are the steps in incident response?",
    "How can organizations prevent phishing attacks?",
    "What are ISO 27001 and SOC 2?",
    "How does security governance improve cloud security?",
]


def inspect_query(query):
    print("\n" + "=" * 90)
    print(f"QUERY: {query}")
    print("=" * 90)

    results = search_documents(
        query,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results.get("distances", [[]])[0]

    for rank, (document, metadata) in enumerate(
        zip(documents, metadatas),
        start=1
    ):
        page = metadata.get("page", "Unknown")
        source = metadata.get("source", "Unknown")

        distance = (
            distances[rank - 1]
            if rank - 1 < len(distances)
            else "Unavailable"
        )

        print(f"\nRANK: {rank}")
        print(f"PAGE: {page}")
        print(f"SOURCE: {source}")
        print(f"RRF distance (lower is better): {distance}")

        print("\nPASSAGE:")
        print("-" * 80)
        print(document[:900])
        print("-" * 80)


def main():
    print("\nRETRIEVAL FAILURE ANALYSIS")
    print("=" * 90)
    print(f"Document: {DOCUMENT_ID}")
    print(f"Queries: {len(FAILURE_QUERIES)}")
    print(f"Top K: {TOP_K}")

    for query in FAILURE_QUERIES:
        inspect_query(query)

    print("\n" + "=" * 90)
    print("FAILURE ANALYSIS COMPLETED")
    print("Production retrieval code was not modified.")


if __name__ == "__main__":
    main()
