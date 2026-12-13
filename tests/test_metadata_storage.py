
from pathlib import Path

from backend.document_loader import extract_pages
from rag.text_splitter import chunk_pages
from rag.vector_store import store_embeddings, collection


def process_document(file_name, document_id):
    file_path = Path("data") / file_name

    if not file_path.exists():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    # Extract pages
    pages = extract_pages(str(file_path))

    # Create chunks and metadata
    chunks, metadatas = chunk_pages(
        pages,
        source_name=file_name
    )

    # Store document
    store_embeddings(
        chunks,
        metadatas,
        document_id=document_id
    )

    print(
        f"Processed {file_name}: "
        f"{len(chunks)} chunks"
    )

    return len(chunks)


def get_document_count(document_id):
    results = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    return len(results["ids"])


def main():
    print("===== MULTI-DOCUMENT STORAGE TEST =====")

    # Process first document
    sample_count = process_document(
        "sample.pdf",
        "sample"
    )

    # Process second document
    case_count = process_document(
        "Case_Study_Diya.pdf",
        "case_study_diya"
    )

    # Verify both documents
    sample_stored = get_document_count("sample")
    case_stored = get_document_count("case_study_diya")

    print("\n===== STORAGE RESULTS =====")
    print("Sample chunks:", sample_stored)
    print("Case study chunks:", case_stored)
    print("Total chunks:", collection.count())

    # Verify first document remains unchanged
    assert sample_stored == sample_count, (
        "Sample document chunks are incorrect."
    )

    # Verify second document remains unchanged
    assert case_stored == case_count, (
        "Case study document chunks are incorrect."
    )

    # Reprocess only the first document
    print("\n===== DUPLICATE PREVENTION TEST =====")

    process_document(
        "sample.pdf",
        "sample"
    )

    sample_after = get_document_count("sample")
    case_after = get_document_count("case_study_diya")

    print("\nSample chunks after reprocessing:", sample_after)
    print("Case study chunks after reprocessing:", case_after)
    print("Total chunks after reprocessing:", collection.count())

    # Verify no duplicates and no data loss
    assert sample_after == sample_count, (
        "Duplicate chunks detected in sample."
    )

    assert case_after == case_count, (
        "Reprocessing sample affected the case study."
    )

    assert collection.count() == sample_count + case_count, (
        "Unexpected total chunk count."
    )

    print("\nSUCCESS: Multi-document isolation verified!")
    print("SUCCESS: Duplicate prevention verified!")


if __name__ == "__main__":
    main()
