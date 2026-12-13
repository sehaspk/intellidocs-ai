
from backend.document_loader import extract_text

file_path = "data/sample.pdf"

text = extract_text(file_path)

print("\n========== EXTRACTED TEXT ==========\n")
print(text)

print("\n========== TEST RESULT ==========\n")

if text:
    print("SUCCESS: Document text extracted!")
else:
    print("WARNING: No text found in document.")
