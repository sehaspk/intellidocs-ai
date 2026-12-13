
import re
from rag.retriever import search_documents


DOCUMENT_ID = "case_study_diya"
TOP_K = 5


def is_responsibility_query(query):
    text = query.lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    patterns = [
        r"\bresponsibilities of (?:aws )?customers?\b",
        r"\bresponsibility of (?:aws )?customers?\b",
        r"\b(?:aws )?customer responsibilities\b",
        r"\b(?:aws )?customers? responsibilities\b",
        r"\b(?:aws )?customers? are responsible for\b",
        r"\b(?:aws )?customers? responsible for\b",
        r"\bcustomer s (?:responsibility|responsibilities)\b",
        r"\bcustomer s (?:obligation|obligations|duties)\b",
        r"\bcustomers s (?:responsibility|responsibilities)\b",
        r"\bcustomer (?:duties|obligations)\b",
        r"\b(?:aws )?customers? (?:duties|obligations)\b",
        r"\bcustomer side of (?:the )?(?:shared )?responsibility\b",
        r"\bcustomer side of cloud security\b",
        r"\bcustomer-owned security\b",
        r"\bwhat (?:must|should|do) (?:aws )?customers? "
        r"(?:do|secure|protect|manage|configure)\b",
        r"\bwhat do customers need to\b",
        r"\bwhat must customers\b",
        r"\bwhat should customers\b",
        r"\bwhat (?:must|should) (?:we|i) "
        r"(?:secure|protect|manage|configure) ourselves\b",
        r"\bwhat are our responsibilities in aws\b",
        r"\bwhat must we manage ourselves in aws\b",
        r"\bwhat do we need to secure ourselves in aws\b",
        r"\bwho is responsible for .{0,80}\b(?:aws|cloud|cloud security)\b",
        r"\bwhich security tasks fall to customers\b",
        r"\bwhich tasks are the customer s responsibility\b",
        r"\bwhich tasks are the customers responsibility\b",
        r"\bwhich tasks belong to customers\b",
    ]

    return any(re.search(pattern, text) for pattern in patterns)


def reformulate_query(query):
    return f"AWS customer responsibility {query}"


def retrieve(query):
    result = search_documents(
        query,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]

    pages = []

    for metadata in metadatas:
        page = metadata.get("page")

        if page is None:
            page = metadata.get("page_number")

        if page is not None:
            pages.append(int(page))

    return pages, documents


def calculate_metrics(retrieved_pages, relevant_pages):
    retrieved = retrieved_pages[:TOP_K]

    relevant_count = sum(
        page in relevant_pages for page in retrieved
    )

    precision = relevant_count / TOP_K
    recall = relevant_count / len(relevant_pages)

    reciprocal_rank = 0.0

    for rank, page in enumerate(retrieved, start=1):
        if page in relevant_pages:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank


GENERAL_CASES = [
    {
        "query": "What are the responsibilities of AWS customers?",
        "relevant_pages": [4, 19, 24]
    },
    {
        "query": "IAM permissions",
        "relevant_pages": [7, 19, 27, 29, 31]
    },
    {
        "query": "MFA",
        "relevant_pages": [8, 18, 21, 27, 29, 30]
    },
    {
        "query": "CloudTrail monitoring",
        "relevant_pages": [6, 12, 18, 31, 33]
    },
    {
        "query": "DDoS attacks",
        "relevant_pages": [5, 15, 25, 31]
    },
    {
        "query": "How does AWS encryption protect sensitive data?",
        "relevant_pages": [8, 9, 21, 28]
    },
    {
        "query": "How should organizations manage cryptographic keys?",
        "relevant_pages": [8, 9]
    },
    {
        "query": "What network security controls does AWS provide?",
        "relevant_pages": [6, 9, 19, 20, 30]
    },
    {
        "query": "How do backups and disaster recovery protect cloud systems?",
        "relevant_pages": [10, 11, 28, 30, 31]
    },
    {
        "query": "What are the steps in incident response?",
        "relevant_pages": [13, 23, 29]
    },
    {
        "query": "What causes data breaches in cloud environments?",
        "relevant_pages": [14, 23, 25, 31]
    },
    {
        "query": "What are ISO 27001 and SOC 2?",
        "relevant_pages": [17]
    },
    {
        "query": "How does security governance improve cloud security?",
        "relevant_pages": [20, 21]
    },
    {
        "query": "How can organizations prevent phishing attacks?",
        "relevant_pages": [21, 31]
    },
    {
        "query": "How should third-party cloud access be managed?",
        "relevant_pages": [7, 16]
    }
]


RESPONSIBILITY_CASES = [
    "What must AWS customers do to protect account credentials and identities?",
    "What should AWS customers do to configure IAM permissions correctly?",
    "What must AWS customers do to secure operating systems and applications?",
    "What should AWS customers do to protect application data?",
    "What must AWS customers do to configure network controls?",
    "What should AWS customers do to enable suitable encryption?",
    "What must AWS customers do to monitor activity and respond to security events?",
]


def evaluate_general_cases():
    print("\nPART A: GENERAL RETRIEVAL")
    print("=" * 90)

    totals = {
        "baseline": [0.0, 0.0, 0.0],
        "router": [0.0, 0.0, 0.0],
    }

    for index, case in enumerate(GENERAL_CASES, start=1):
        query = case["query"]
        relevant = case["relevant_pages"]

        print(f"\nQuery {index}: {query}")

        for approach in ["baseline", "router"]:
            detected = is_responsibility_query(query)

            if approach == "router" and detected:
                search_query = reformulate_query(query)
            else:
                search_query = query

            pages, _ = retrieve(search_query)

            precision, recall, mrr = calculate_metrics(
                pages, relevant
            )

            totals[approach][0] += precision
            totals[approach][1] += recall
            totals[approach][2] += mrr

            print(
                f"{approach}: pages={pages} "
                f"P@5={precision:.2f} "
                f"R@5={recall:.2f} "
                f"MRR={mrr:.2f}"
            )

        print(f"Router detected responsibility intent: {detected}")

    print("\nGENERAL RETRIEVAL SUMMARY")
    print("-" * 60)

    for approach, values in totals.items():
        count = len(GENERAL_CASES)

        print(f"\n{approach.upper()}")
        print(f"Mean Precision@5: {values[0] / count:.4f}")
        print(f"Mean Recall@5:    {values[1] / count:.4f}")
        print(f"Mean MRR:         {values[2] / count:.4f}")


def evaluate_responsibility_cases():
    print("\n\nPART B: RESPONSIBILITY RETRIEVAL")
    print("=" * 90)

    baseline_found = 0
    router_found = 0
    baseline_ranks = []
    router_ranks = []

    for index, query in enumerate(RESPONSIBILITY_CASES, start=1):
        print(f"\nClaim {index}: {query}")

        baseline_pages, _ = retrieve(query)

        detected = is_responsibility_query(query)

        if detected:
            routed_query = reformulate_query(query)
        else:
            routed_query = query

        router_pages, _ = retrieve(routed_query)

        baseline_rank = (
            baseline_pages.index(19) + 1
            if 19 in baseline_pages else None
        )

        router_rank = (
            router_pages.index(19) + 1
            if 19 in router_pages else None
        )

        if baseline_rank is not None:
            baseline_found += 1
            baseline_ranks.append(baseline_rank)

        if router_rank is not None:
            router_found += 1
            router_ranks.append(router_rank)

        print(
            f"Router detected: {detected}\n"
            f"Baseline pages: {baseline_pages}, "
            f"page 19 rank: {baseline_rank}\n"
            f"Router pages:   {router_pages}, "
            f"page 19 rank: {router_rank}"
        )

    print("\nRESPONSIBILITY RETRIEVAL SUMMARY")
    print("-" * 60)

    print(
        f"Baseline page 19 retrieved: "
        f"{baseline_found}/{len(RESPONSIBILITY_CASES)}"
    )

    print(
        f"Router page 19 retrieved:   "
        f"{router_found}/{len(RESPONSIBILITY_CASES)}"
    )

    baseline_average = (
        sum(baseline_ranks) / len(baseline_ranks)
        if baseline_ranks else 0
    )

    router_average = (
        sum(router_ranks) / len(router_ranks)
        if router_ranks else 0
    )

    print(f"Baseline average page rank: {baseline_average:.4f}")
    print(f"Router average page rank:   {router_average:.4f}")


def main():
    print("\nQUERY ROUTER REAL RETRIEVAL EVALUATION")
    print("=" * 90)

    evaluate_general_cases()
    evaluate_responsibility_cases()

    print("\n" + "=" * 90)
    print("EXPERIMENT COMPLETED")
    print("Production retrieval code was not modified.")


if __name__ == "__main__":
    main()
