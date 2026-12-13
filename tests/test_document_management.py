
from rag.vector_store import (
    collection,
    list_documents,
    get_document_stats,
    delete_document
)


def main():

    print("===== DOCUMENT MANAGEMENT TEST =====")

    # Test 1: List stored documents
    documents = list_documents()

    print("\nSTORED DOCUMENTS:")

    for document in documents:
        print(document)

    assert documents, "No documents found in ChromaDB."

    # Test 2: Check statistics
    for document in documents:

        stats = get_document_stats(
            document["document_id"]
        )

        assert stats is not None

        print("\nDOCUMENT STATISTICS:")
        print(stats)

    # Test 3: Create a temporary test record
    test_id = "temporary_delete_test"

    collection.delete(
        where={"document_id": test_id}
    )

    collection.upsert(
        ids=[f"{test_id}_0"],
        documents=["Temporary test document"],
        embeddings=[[0.0] * 384],
        metadatas=[{
            "document_id": test_id,
            "source": "temporary_test.pdf",
            "page": 1
        }]
    )

    print("\nTemporary test document created.")

    # Test 4: Delete the temporary document
    deleted_count = delete_document(test_id)

    assert deleted_count == 1

    remaining = collection.get(
        where={"document_id": test_id}
    )

    assert len(remaining["ids"]) == 0

    print("SUCCESS: Temporary document deleted.")

    # Test 5: Confirm original documents remain
    final_documents = list_documents()

    print("\nREMAINING DOCUMENTS:")

    for document in final_documents:
        print(document)

    assert len(final_documents) == len(documents)

    print("\nSUCCESS: Original documents are untouched.")
    print("SUCCESS: Document management tests passed!")


if __name__ == "__main__":
    main()
