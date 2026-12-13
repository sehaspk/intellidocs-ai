
from backend.document_loader import extract_pages

pages = extract_pages("data/sample.pdf")

print("\n===== PAGE EXTRACTION TEST =====")

print("Total pages extracted:", len(pages))

for page in pages[:3]:

    print("\nPage number:", page["page"])
    print("Text preview:", page["text"][:200])

print("\nSUCCESS: Page extraction completed!")
