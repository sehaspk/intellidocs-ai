
import re

from rag.retriever import search_documents


QUESTION = "What network security controls does AWS provide?"

CLAIM = (
    "Security Groups act as virtual firewalls for AWS resources "
    "and can be configured to allow only required network connections."
)

DOCUMENT_ID = "case_study_diya"
TOP_K = 5

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "and", "or", "but",
    "to", "of", "in", "on", "for", "with", "by",
    "from", "as", "at", "that", "this", "these",
    "those", "it", "they", "their", "its", "both",
    "can", "could", "should", "would", "may",
    "might", "must", "such", "only", "other",
    "into", "than", "then", "also", "do", "does",
    "did", "have", "has", "had", "what", "how"
}


def tokenize(text):

    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )


def get_important_terms(text):

    tokens = tokenize(text)

    return [
        token
        for token in tokens
        if token not in STOPWORDS and len(token) > 1
    ]


def main():

    print("\nDETERMINISTIC EVIDENCE VALIDATION")
    print("=" * 80)

    # Step 1: Retrieve evidence
    print("\nRetrieving document evidence...")

    results = search_documents(
        QUESTION,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []

    if not documents:
        print("No evidence retrieved.")
        return

    # Step 2: Display claim
    print(f"\nClaim:\n{CLAIM}")

    # Step 3: Combine retrieved evidence
    evidence_text = " ".join(documents)

    evidence_terms = set(tokenize(evidence_text))
    claim_terms = get_important_terms(CLAIM)

    # Step 4: Compare claim terms with evidence
    matched_terms = []
    missing_terms = []

    for term in claim_terms:

        if term in evidence_terms:
            matched_terms.append(term)
        else:
            missing_terms.append(term)

    # Step 5: Calculate lexical coverage
    total_terms = len(claim_terms)

    if total_terms == 0:
        print("\nNo important terms found in claim.")
        return

    coverage = len(matched_terms) / total_terms

    # Step 6: Display results
    print("\n" + "=" * 80)
    print("TERM COMPARISON")
    print("=" * 80)

    print("\nImportant claim terms:")
    print(", ".join(claim_terms))

    print("\nMatched terms:")
    print(", ".join(matched_terms) if matched_terms else "None")

    print("\nMissing terms:")
    print(", ".join(missing_terms) if missing_terms else "None")

    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    print(f"Total important terms: {total_terms}")
    print(f"Matched terms: {len(matched_terms)}")
    print(f"Missing terms: {len(missing_terms)}")
    print(f"Lexical coverage: {coverage:.2%}")

    # This is a conservative lexical screening rule,
    # not a factual entailment test.
    if missing_terms:
        status = "INSUFFICIENT LEXICAL EVIDENCE"
    else:
        status = "LEXICALLY COVERED - MANUAL REVIEW REQUIRED"

    print(f"\nScreening result: {status}")

    print("\nIMPORTANT:")
    print(
        "Matching words does not prove that a claim is factually "
        "supported. Missing words do not always prove a claim is "
        "false. This experiment only measures lexical coverage."
    )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
