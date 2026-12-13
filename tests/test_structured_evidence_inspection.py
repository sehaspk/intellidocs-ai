
from rag.retriever import search_documents

QUESTIONS = [
    "DDoS attacks",
    "CloudTrail monitoring",
    "How can organizations prevent phishing attacks?",
]

print("=" * 75)
print("STRUCTURED ANSWER EVIDENCE INSPECTION")

for question in QUESTIONS:
    print("\n" + "=" * 75)
    print("QUESTION:", question)

    results = search_documents(
        question,
        n_results=5,
        document_id="case_study_diya"
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []

    if not documents:
        print("NO EVIDENCE FOUND")
        continue

    for index, document in enumerate(documents):
        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        )

        print("\n" + "-" * 65)
        print(f"E{index + 1}")
        print("PAGE:", metadata.get("page"))
        print("SOURCE:", metadata.get("source"))
        print("DOCUMENT ID:", metadata.get("document_id"))
        print("EVIDENCE:")
        print(document[:1200])

print("\n" + "=" * 75)
print("INSPECTION COMPLETED")
