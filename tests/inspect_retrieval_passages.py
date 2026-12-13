
from rag.vector_store import collection


DOCUMENT_ID = "case_study_diya"

PAGES_TO_INSPECT = [
    7, 8, 13, 16, 17, 19, 20, 21, 23, 29, 31, 32
]


def inspect_pages():
    records = collection.get(
        where={
            "document_id": DOCUMENT_ID
        },
        include=[
            "documents",
            "metadatas"
        ]
    )

    selected = []

    for record_id, document, metadata in zip(
        records["ids"],
        records["documents"],
        records["metadatas"]
    ):
        try:
            page = int(metadata.get("page"))
        except (TypeError, ValueError):
            continue

        if page in PAGES_TO_INSPECT:
            selected.append({
                "page": page,
                "chunk": metadata.get("chunk_index", 0),
                "document": document
            })

    selected.sort(
        key=lambda item: (
            item["page"],
            item["chunk"]
        )
    )

    print("\nFULL PASSAGE INSPECTION")
    print("=" * 75)

    for item in selected:
        print(
            f"\nPAGE {item['page']} | "
            f"CHUNK {item['chunk']}"
        )
        print("-" * 75)
        print(item["document"])

    print("\n" + "=" * 75)
    print("INSPECTION COMPLETED")
    print("Total passages:", len(selected))


if __name__ == "__main__":
    inspect_pages()
