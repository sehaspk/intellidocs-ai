
import re

from rag.retriever import search_documents


QUESTION = "What network security controls does AWS provide?"

CLAIM = (
    "Security Groups do not allow required network connections."
)

DOCUMENT_ID = "case_study_diya"
TOP_K = 5

NEGATION_WORDS = {
    "not",
    "no",
    "never",
    "neither",
    "nor",
    "without",
    "cannot",
    "can't",
    "dont",
    "doesnt",
    "didnt",
    "isnt",
    "arent",
    "wasnt",
    "werent"
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "and", "or", "but",
    "to", "of", "in", "on", "for", "with", "by",
    "from", "as", "at", "that", "this", "these",
    "those", "it", "they", "their", "its", "both",
    "can", "could", "should", "would", "may",
    "might", "must", "do", "does", "did",
    "have", "has", "had", "what", "how"
}


def tokenize(text):

    return re.findall(
        r"\b[a-zA-Z0-9']+\b",
        text.lower()
    )


def get_important_terms(text):

    return {
        token
        for token in tokenize(text)
        if token not in STOPWORDS
        and token not in NEGATION_WORDS
        and len(token) > 1
    }


def get_negation_words(text):

    return {
        token
        for token in tokenize(text)
        if token in NEGATION_WORDS
    }


def split_sentences(text):

    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def find_best_evidence_sentence(claim, documents):

    claim_terms = get_important_terms(claim)

    best_sentence = None
    best_score = 0

    for document in documents:

        sentences = split_sentences(document)

        for sentence in sentences:

            sentence_terms = get_important_terms(sentence)

            overlap = claim_terms.intersection(sentence_terms)

            if len(overlap) > best_score:

                best_score = len(overlap)
                best_sentence = sentence

    return best_sentence, best_score


def main():

    print("\nDETERMINISTIC NEGATION DETECTION EXPERIMENT")
    print("=" * 80)

    # Step 1: Retrieve evidence
    print("\nRetrieving document evidence...")

    results = search_documents(
        QUESTION,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = results.get("documents") or [[]]
    documents = documents[0] if documents else []

    if not documents:

        print("No evidence retrieved.")
        return

    # Step 2: Display claim
    print("\nCLAIM:")
    print(CLAIM)

    # Step 3: Find the most relevant evidence sentence
    best_sentence, match_score = find_best_evidence_sentence(
        CLAIM,
        documents
    )

    if best_sentence is None:

        print("\nNo matching evidence sentence found.")
        return

    print("\n" + "=" * 80)
    print("MOST RELEVANT EVIDENCE SENTENCE")
    print("=" * 80)

    print(best_sentence)

    # Step 4: Detect negation
    claim_negations = get_negation_words(CLAIM)
    evidence_negations = get_negation_words(best_sentence)

    print("\n" + "=" * 80)
    print("NEGATION ANALYSIS")
    print("=" * 80)

    print(
        "\nClaim negation:",
        ", ".join(sorted(claim_negations))
        if claim_negations else "None"
    )

    print(
        "Evidence negation:",
        ", ".join(sorted(evidence_negations))
        if evidence_negations else "None"
    )

    # Step 5: Compare polarity
    if bool(claim_negations) != bool(evidence_negations):

        status = "POSSIBLE POLARITY CONTRADICTION"

    elif claim_negations and evidence_negations:

        status = "NEGATION PRESENT - MANUAL REVIEW REQUIRED"

    else:

        status = "NO NEGATION MISMATCH DETECTED"

    # Step 6: Display result
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    print(f"Evidence sentence overlap: {match_score} terms")
    print(f"Claim negation detected: {bool(claim_negations)}")
    print(f"Evidence negation detected: {bool(evidence_negations)}")

    print(f"\nScreening result: {status}")

    print("\nIMPORTANT:")
    print(
        "This experiment detects possible negation mismatches. "
        "It does not fully understand sentence meaning, double "
        "negation, exceptions, or complex statements. Manual "
        "verification is still necessary."
    )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
