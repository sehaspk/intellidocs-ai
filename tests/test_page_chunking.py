
from backend.document_loader import extract_pages
from rag.text_splitter import chunk_pages

pages = extract_pages("data/sample.pdf")

chunks, metadatas = chunk_pages(
    pages,
    source_name="Case_Study_Diya.pdf"
)

print("\n===== PAGE CHUNKING TEST =====")

print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

for i in range(min(5, len(chunks))):

    print(f"\nChunk {i + 1}")
    print("Source:", metadatas[i]["source"])
    print("Page:", metadatas[i]["page"])
    print("Text:", chunks[i][:150])

print("\nSUCCESS: Page metadata created!")
