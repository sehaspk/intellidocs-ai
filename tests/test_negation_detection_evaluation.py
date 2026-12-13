
import re

from rag.retriever import search_documents


QUESTION = "What network security controls does AWS provide?"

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


# Expected mismatch is based on manual analysis.
TEST_CASES = [
    {
        "claim": (
            "Security Groups allow required network connections."
        ),
        "expected_mismatch": False,
        "description": "Compatible positive statement"
    },
    {
        "claim": (
            "Security Groups do not allow required network connections."
        ),
        "expected_mismatch": True,
        "description": "Direct negation contradiction"
    },
    {
        "claim": (
            "Security Groups cannot allow required network connections."
        ),
        "expected_mismatch": True,
        "description": "Cannot-based contradiction"
    },
    {
        "claim": (
            "Security Groups never allow required network connections."
        ),
        "expected_mismatch": True,
        "description": "Never-based contradiction"
    },
    {
        "claim": (
            "Security Groups do not block required network connections."
        ),
        "expected_mismatch": False,
        "description": "Compatible meaning with different wording"
    },
    {
        "claim": (
            "Security Groups are incapable of allowing "
            "required network connections."
        ),
        "expected_mismatch": True,
        "description": "Contradiction without a recognized negation word"
    }
]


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

        for sentence in split_sentences(document):

            sentence_terms = get_important_terms(sentence)

            overlap = claim_terms.intersection(sentence_terms)

            if len(overlap) > best_score:

                best_score = len(overlap)
                best_sentence = sentence

    return best_sentence, best_score


def detect_polarity_mismatch(claim, evidence):

    claim_negations = get_negation_words(claim)
    evidence_negations = get_negation_words(evidence)

    mismatch = (
        bool(claim_negations) != bool(evidence_negations)
    )

    return mismatch, claim_negations, evidence_negations


def main():

    print("\nNEGATION DETECTION EVALUATION")
    print("=" * 85)

    # Retrieve evidence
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

    # Find evidence using a representative positive claim
    reference_claim = (
        "Security Groups allow required network connections."
    )

    evidence, score = find_best_evidence_sentence(
        reference_claim,
        documents
    )

    if evidence is None:

        print("No relevant evidence sentence found.")
        return

    print("\nREFERENCE EVIDENCE:")
    print(evidence)

    print("\n" + "=" * 85)
    print("TEST RESULTS")
    print("=" * 85)

    true_positive = 0
    false_positive = 0
    true_negative = 0
    false_negative = 0

    for index, test in enumerate(TEST_CASES, start=1):

        claim = test["claim"]
        expected = test["expected_mismatch"]

        predicted, claim_negations, evidence_negations = (
            detect_polarity_mismatch(claim, evidence)
        )

        if predicted and expected:
            result = "TRUE POSITIVE"
            true_positive += 1

        elif predicted and not expected:
            result = "FALSE POSITIVE"
            false_positive += 1

        elif not predicted and not expected:
            result = "TRUE NEGATIVE"
            true_negative += 1

        else:
            result = "FALSE NEGATIVE"
            false_negative += 1

        print(f"\nTEST {index}: {test['description']}")
        print("-" * 85)

        print(f"Claim: {claim}")

        print(
            "Claim negation:",
            sorted(claim_negations) if claim_negations else "None"
        )

        print(
            "Evidence negation:",
            sorted(evidence_negations) if evidence_negations else "None"
        )

        print(f"Expected mismatch: {expected}")
        print(f"Detected mismatch: {predicted}")
        print(f"Result: {result}")

    # Evaluation summary
    total = len(TEST_CASES)
    correct = true_positive + true_negative

    accuracy = correct / total if total else 0

    print("\n" + "=" * 85)
    print("EVALUATION SUMMARY")
    print("=" * 85)

    print(f"Total test cases: {total}")
    print(f"True positives: {true_positive}")
    print(f"False positives: {false_positive}")
    print(f"True negatives: {true_negative}")
    print(f"False negatives: {false_negative}")

    print(f"\nAccuracy: {accuracy:.2%}")

    print("\nIMPORTANT:")
    print(
        "This is a small controlled experiment. Accuracy here "
        "does not establish real-world contradiction detection "
        "reliability. The detector only compares the presence "
        "of predefined negation words."
    )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
