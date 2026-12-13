from backend.document_loader import extract_text
from rag.text_splitter import chunk_text
from rag.vector_store import store_embeddings


# Read the PDF
text = extract_text("data/sample.pdf")

# Split text into chunks
chunks = chunk_text(text)

# Store chunks and embeddings in ChromaDB
store_embeddings(chunks)

print("\n===== VECTOR DATABASE TEST =====")
print("Total chunks stored:", len(chunks))
print("SUCCESS: ChromaDB test completed!")