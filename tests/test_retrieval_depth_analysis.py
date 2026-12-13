
from rag.retriever import calculate_bm25_scores, reciprocal_rank_fusion
from rag.embedding_generator import generate_embeddings
from rag.vector_store import collection


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

CANDIDATE_DEPTHS = [5, 10, 15, 20, 33]

EVALUATION_CASES = [
    {
        "name": "Incident response",
        "query": "What are the steps in incident response?",
        "relevant_pages": [13, 23, 29],
        "target_pages": [13, 23, 29],
    },
    {
        "name": "Phishing prevention",
        "query": "How can organizations prevent phishing attacks?",
        "relevant_pages": [21, 31],
        "target_pages": [21, 25, 31],
    },
    {
        "name": "ISO and SOC",
        "query": "What are ISO 27001 and SOC 2?",
        "relevant_pages": [17],
        "target_pages": [17],
    },
    {
        "name": "Security governance",
        "query": "How does security governance improve cloud security?",
        "relevant_pages": [20, 21],
        "target_pages": [20, 21],
    },
]


def get_page(metadata):
    return metadata.get("page", metadata.get("page_number", "?"))


def get_ranked_pages(records, scores=None):
    ranked = []

    for index, record in enumerate(records):
        metadata = record["metadata"]

        ranked.append({
            "id": record["id"],
            "document": record["document"],
            "metadata": metadata,
            "page": get_page(metadata),
            "score": scores[index] if scores is not None else 0,
        })

    if scores is not None:
        ranked.sort(key=lambda item: item["score"], reverse=True)

    return ranked


def main():
    print("\nFULL RETRIEVAL RANKING-DEPTH ANALYSIS")
    print("=" * 85)

    stored = collection.get(
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas"],
    )

    if not stored["ids"]:
        print("No documents found.")
        return

    records = []

    for record_id, document, metadata in zip(
        stored["ids"],
        stored["documents"],
        stored["metadatas"],
    ):
        records.append({
            "id": record_id,
            "document": document,
            "metadata": metadata,
        })

    print("Document:", DOCUMENT_ID)
    print("Total chunks:", len(records))
    print("Candidate depths:", CANDIDATE_DEPTHS)

    documents = [record["document"] for record in records]
    embeddings = generate_embeddings(documents)

    for case in EVALUATION_CASES:
        query = case["query"]

        print("\n" + "=" * 85)
        print("QUERY:", case["name"])
        print("Question:", query)
        print("Relevant pages:", case["relevant_pages"])

        query_embedding = generate_embeddings([query])[0]

        semantic_result = collection.query(
            query_embeddings=[query_embedding],
            n_results=len(records),
            where={"document_id": DOCUMENT_ID},
            include=["documents", "metadatas", "distances"],
        )

        semantic_records = []

        for record_id, document, metadata in zip(
            semantic_result["ids"][0],
            semantic_result["documents"][0],
            semantic_result["metadatas"][0],
        ):
            semantic_records.append({
                "id": record_id,
                "document": document,
                "metadata": metadata,
            })

        semantic_pages = [
            get_page(record["metadata"])
            for record in semantic_records
        ]

        bm25_scores = calculate_bm25_scores(query, documents)

        keyword_records = get_ranked_pages(records, bm25_scores)

        keyword_records = [
            record for record in keyword_records
            if record["score"] > 0
        ]

        keyword_pages = [
            record["page"] for record in keyword_records
        ]

        print("\nFULL RANKING POSITIONS")

        for page in case["target_pages"]:
            semantic_rank = (
                semantic_pages.index(page) + 1
                if page in semantic_pages else "Not found"
            )

            keyword_rank = (
                keyword_pages.index(page) + 1
                if page in keyword_pages else "Not found"
            )

            print(
                f"Page {page}: "
                f"Semantic rank = {semantic_rank}, "
                f"BM25 rank = {keyword_rank}"
            )

        print("\nTOP 15 SEMANTIC PAGES:")
        print(semantic_pages[:15])

        print("\nTOP 15 BM25 PAGES:")
        print(keyword_pages[:15])

        print("\nCANDIDATE DEPTH COMPARISON")

        for depth in CANDIDATE_DEPTHS:
            semantic_candidates = semantic_records[:depth]
            keyword_candidates = keyword_records[:depth]

            fused = reciprocal_rank_fusion(
                semantic_candidates,
                keyword_candidates,
            )

            fused = fused[:TOP_K]

            page_lookup = {
                record["id"]: get_page(record["metadata"])
                for record in records
            }

            fused_pages = [
                page_lookup[item["id"]]
                for item in fused
            ]

            relevant_found = sum(
                1 for page in fused_pages
                if page in case["relevant_pages"]
            )

            print(
                f"Depth {depth:2}: "
                f"Pages = {fused_pages} | "
                f"Relevant = {relevant_found}/{TOP_K}"
            )


if __name__ == "__main__":
    main()
