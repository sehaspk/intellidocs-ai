
from rag.retriever import search_documents


print("===== DOCUMENT-AWARE RETRIEVAL TEST =====")

question = "What are the responsibilities of AWS customers?"

# Test 1: Search using document ID
results = search_documents(
    question,
    n_results=3,
    document_id="case_study_diya"
)

documents = results["documents"][0]
metadatas = results["metadatas"][0]

print("\n===== DOCUMENT ID FILTER TEST =====")

for index, document in enumerate(documents):
    metadata = metadatas[index]

    print(f"\nResult {index + 1}")
    print("Document ID:", metadata.get("document_id"))
    print("Source:", metadata.get("source"))
    print("Page:", metadata.get("page"))
    print("Text:", document[:250])

assert documents, "No documents retrieved!"

assert all(
    metadata.get("document_id") == "case_study_diya"
    for metadata in metadatas
), "Incorrect document returned!"

print("\nSUCCESS: Document ID filtering works!")

# Test 2: Search using both filters
results = search_documents(
    question,
    n_results=3,
    source_name="sample.pdf",
    document_id="sample"
)

metadatas = results["metadatas"][0]

assert metadatas, "No results for combined filters!"

assert all(
    metadata.get("source") == "sample.pdf"
    and metadata.get("document_id") == "sample"
    for metadata in metadatas
), "Combined filtering returned incorrect documents!"

print("SUCCESS: Combined document and filename filtering works!")
