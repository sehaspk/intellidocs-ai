
from backend.document_loader import extract_text
from rag.text_splitter import chunk_text

# Read the PDF
text = extract_text("data/sample.pdf")

# Split the extracted text
chunks = chunk_text(text, chunk_size=500, overlap=100)

# Display results
print("\n===== CHUNKING RESULTS =====")

print("Total words:", len(text.split()))
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\n--- CHUNK {i} ---")
    print(chunk[:200])
