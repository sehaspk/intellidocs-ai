from rag.retriever import search_documents


question = "How can I secure data in AWS cloud?"


results = search_documents(question)

print("\n===== SEARCH RESULTS =====")

for i, document in enumerate(results["documents"][0], start=1):

    print(f"\n--- Result {i} ---")
    print(document)

print("\nSUCCESS: Semantic search completed!")