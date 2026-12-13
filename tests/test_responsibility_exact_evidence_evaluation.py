
import re
from rag.retriever import search_documents


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

TEST_CASES = [
    {
        "claim": "Protect account credentials and identities.",
        "query": "What must AWS customers do to protect account credentials and identities?",
        "evidence": "Protect account credentials and identities."
    },
    {
        "claim": "Configure IAM permissions correctly.",
        "query": "What should AWS customers do to configure IAM permissions correctly?",
        "evidence": "Configure IAM permissions correctly."
    },
    {
        "claim": "Secure operating systems and applications where applicable.",
        "query": "What must AWS customers do to secure operating systems and applications?",
        "evidence": "Secure operating systems and applications where applicable."
    },
    {
        "claim": "Protect application data.",
        "query": "What should AWS customers do to protect application data?",
        "evidence": "Protect application data."
    },
    {
        "claim": "Configure network controls.",
        "query": "What must AWS customers do to configure network controls?",
        "evidence": "Configure network controls."
    },
    {
        "claim": "Enable suitable encryption.",
        "query": "What should AWS customers do to enable suitable encryption?",
        "evidence": "Enable suitable encryption."
    },
    {
        "claim": "Monitor activity and respond to security events.",
        "query": "What must AWS customers do to monitor activity and respond to security events?",
        "evidence": "Monitor activity and respond to security events."
    },
]


def normalize(text):
    text = (text or "").lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def retrieve(query):
    result = search_documents(
        query,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]

    return documents, metadatas


def find_exact_evidence(documents, expected_evidence):
    expected = normalize(expected_evidence)

    for index, document in enumerate(documents):
        if expected in normalize(document):
            return index + 1

    return None


def evaluate():
    print("\nRESPONSIBILITY EXACT EVIDENCE EVALUATION")
    print("=" * 90)

    baseline_found = 0
    router_found = 0

    baseline_ranks = []
    router_ranks = []

    for index, case in enumerate(TEST_CASES, start=1):
        query = case["query"]
        evidence = case["evidence"]

        baseline_docs, baseline_metadata = retrieve(query)

        reformulated_query = f"AWS customer responsibility {query}"

        router_docs, router_metadata = retrieve(reformulated_query)

        baseline_rank = find_exact_evidence(
            baseline_docs, evidence
        )

        router_rank = find_exact_evidence(
            router_docs, evidence
        )

        if baseline_rank is not None:
            baseline_found += 1
            baseline_ranks.append(baseline_rank)

        if router_rank is not None:
            router_found += 1
            router_ranks.append(router_rank)

        print(f"\nCLAIM {index}: {case['claim']}")
        print(f"Original query: {query}")

        print(
            f"Baseline exact evidence: "
            f"{baseline_rank if baseline_rank else 'NOT FOUND'}"
        )

        print(
            f"Router exact evidence:   "
            f"{router_rank if router_rank else 'NOT FOUND'}"
        )

    total = len(TEST_CASES)

    baseline_average = (
        sum(baseline_ranks) / len(baseline_ranks)
        if baseline_ranks else 0
    )

    router_average = (
        sum(router_ranks) / len(router_ranks)
        if router_ranks else 0
    )

    print("\n" + "=" * 90)
    print("FINAL EXACT EVIDENCE SUMMARY")
    print("=" * 90)

    print(
        f"Baseline exact evidence: "
        f"{baseline_found}/{total} "
        f"({baseline_found / total:.2%})"
    )

    print(
        f"Router exact evidence:   "
        f"{router_found}/{total} "
        f"({router_found / total:.2%})"
    )

    print(f"\nBaseline average evidence rank: {baseline_average:.4f}")
    print(f"Router average evidence rank:   {router_average:.4f}")

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    evaluate()
