
from backend.document_loader import extract_text
from rag.text_splitter import chunk_text
from rag.embedding_generator import generate_embeddings

# Extract PDF text
text = extract_text("data/sample.pdf")

# Create chunks
chunks = chunk_text(text)

# Generate embeddings
embeddings = generate_embeddings(chunks)

print("\n===== EMBEDDING RESULTS =====")

print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

print("\nSUCCESS: Embeddings generated!")
