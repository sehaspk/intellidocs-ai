
from rag.embedding_generator import generate_embeddings
from rag.retriever import (
    calculate_bm25_scores,
    reciprocal_rank_fusion,
)
from rag.vector_store import collection


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

EVALUATION_CASES = [
    {
        "query": "What are the responsibilities of AWS customers?",
        "expanded": "What are the responsibilities of AWS customers under the shared responsibility model, including IAM identities, applications, data, network controls, encryption and monitoring?",
        "relevant_pages": [4, 19, 24],
    },
    {
        "query": "IAM permissions",
        "expanded": "IAM users, groups, roles, policies, permissions, least privilege, temporary credentials and reviewing excessive access permissions.",
        "relevant_pages": [7, 19, 27, 29, 31],
    },
    {
        "query": "MFA",
        "expanded": "Multi-factor authentication MFA, identity verification, authentication, passwords and securing user access.",
        "relevant_pages": [8, 18, 21, 27, 29, 30],
    },
    {
        "query": "CloudTrail monitoring",
        "expanded": "AWS CloudTrail logs, API activity, audit events, monitoring, security monitoring and CloudWatch.",
        "relevant_pages": [6, 12, 18, 31, 33],
    },
    {
        "query": "DDoS attacks",
        "expanded": "Distributed denial of service DDoS attacks, malicious traffic, attack mitigation, availability and network resilience.",
        "relevant_pages": [5, 15, 25, 31],
    },
    {
        "query": "How does AWS encryption protect sensitive data?",
        "expanded": "AWS encryption of sensitive data at rest and in transit, data protection, cryptographic keys and Key Management Service KMS.",
        "relevant_pages": [8, 9, 21, 28],
    },
    {
        "query": "How should organizations manage cryptographic keys?",
        "expanded": "Cryptographic key management, creating keys, using keys, rotating keys, administering keys and restricting key management access.",
        "relevant_pages": [8, 9],
    },
    {
        "query": "What network security controls does AWS provide?",
        "expanded": "AWS network security controls including VPC, security groups, network ACLs, network access restrictions and traffic filtering.",
        "relevant_pages": [6, 9, 19, 20, 30],
    },
    {
        "query": "How do backups and disaster recovery protect cloud systems?",
        "expanded": "Cloud backups, disaster recovery, backup frequency, recovery objectives, restoring systems and testing recovery plans.",
        "relevant_pages": [10, 11, 28, 30, 31],
    },
    {
        "query": "What are the steps in incident response?",
        "expanded": "Incident response steps including detection, analysis, identifying affected resources, containment, eradication, recovery, review and testing the response plan.",
        "relevant_pages": [13, 23, 29],
    },
    {
        "query": "What causes data breaches in cloud environments?",
        "expanded": "Cloud data breach causes including weak credentials, excessive permissions, exposed storage, vulnerable applications, misconfiguration and insider threats.",
        "relevant_pages": [14, 23, 25, 31],
    },
    {
        "query": "What are ISO 27001 and SOC 2?",
        "expanded": "ISO IEC 27001 and SOC 2 security standards, compliance requirements, information security controls and audit processes.",
        "relevant_pages": [17],
    },
    {
        "query": "How does security governance improve cloud security?",
        "expanded": "Cloud security governance, security policies, accountability, standardized configurations, compliance, monitoring and detecting configuration drift.",
        "relevant_pages": [20, 21],
    },
    {
        "query": "How can organizations prevent phishing attacks?",
        "expanded": "Preventing phishing through security awareness training, recognizing suspicious links, fake login pages, safe passwords, MFA and reporting phishing attempts.",
        "relevant_pages": [21, 31],
    },
    {
        "query": "How should third-party cloud access be managed?",
        "expanded": "Third-party cloud access management, external applications, vendors, reviewing access, restricting permissions and applying least privilege to reduce third-party risk.",
        "relevant_pages": [7, 16],
    },
]


def get_page(metadata):
    return metadata.get("page", metadata.get("page_number", "?"))


def get_semantic_results(query, total_chunks):
    query_embedding = generate_embeddings([query])[0]

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=total_chunks,
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas"],
    )

    records = []

    for record_id, document, metadata in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
    ):
        records.append({
            "id": record_id,
            "document": document,
            "metadata": metadata,
        })

    return records[:TOP_K]


def get_keyword_results(query, records, documents):
    scores = calculate_bm25_scores(query, documents)

    ranked = []

    for index, record in enumerate(records):
        ranked.append({
            "id": record["id"],
            "document": record["document"],
            "metadata": record["metadata"],
            "score": scores[index],
        })

    ranked.sort(key=lambda item: item["score"], reverse=True)

    return [
        {
            "id": item["id"],
            "document": item["document"],
            "metadata": item["metadata"],
        }
        for item in ranked[:TOP_K]
        if item["score"] > 0
    ]


def evaluate_retrieval(semantic_query, keyword_query, records, documents, relevant_pages):
    semantic_results = get_semantic_results(
        semantic_query,
        len(records),
    )

    keyword_results = get_keyword_results(
        keyword_query,
        records,
        documents,
    )

    fused = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
    )

    fused = fused[:TOP_K]

    retrieved_pages = [
        get_page(item["metadata"])
        for item in fused
    ]

    relevant_found = sum(
        1 for page in retrieved_pages
        if page in relevant_pages
    )

    precision = relevant_found / TOP_K
    recall = relevant_found / len(relevant_pages)

    reciprocal_rank = 0

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages:
            reciprocal_rank = 1 / rank
            break

    return {
        "pages": retrieved_pages,
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
    }


def main():
    print("\nQUERY EXPANSION EXPERIMENT")
    print("=" * 85)

    stored = collection.get(
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas"],
    )

    if not stored["ids"]:
        print("No documents found.")
        return

    records = []

    for record_id, document, metadata in zip(
        stored["ids"],
        stored["documents"],
        stored["metadatas"],
    ):
        records.append({
            "id": record_id,
            "document": document,
            "metadata": metadata,
        })

    documents = [record["document"] for record in records]

    print("Document:", DOCUMENT_ID)
    print("Total chunks:", len(records))
    print("Evaluation queries:", len(EVALUATION_CASES))
    print("Top K:", TOP_K)

    configurations = {
        "Original baseline": {
            "semantic": "original",
            "keyword": "original",
        },
        "Semantic expansion only": {
            "semantic": "expanded",
            "keyword": "original",
        },
        "BM25 expansion only": {
            "semantic": "original",
            "keyword": "expanded",
        },
        "Both methods expanded": {
            "semantic": "expanded",
            "keyword": "expanded",
        },
    }

    results = {
        name: []
        for name in configurations
    }

    for case_number, case in enumerate(EVALUATION_CASES, start=1):
        print("\n" + "=" * 85)
        print(f"QUERY {case_number}: {case['query']}")

        for name, config in configurations.items():
            semantic_query = (
                case["expanded"]
                if config["semantic"] == "expanded"
                else case["query"]
            )

            keyword_query = (
                case["expanded"]
                if config["keyword"] == "expanded"
                else case["query"]
            )

            evaluation = evaluate_retrieval(
                semantic_query,
                keyword_query,
                records,
                documents,
                case["relevant_pages"],
            )

            results[name].append(evaluation)

            print(
                f"{name:27} | "
                f"Pages: {evaluation['pages']} | "
                f"P: {evaluation['precision']:.2f} | "
                f"R: {evaluation['recall']:.2f} | "
                f"MRR: {evaluation['mrr']:.2f}"
            )

    print("\n" + "=" * 85)
    print("FINAL QUERY EXPANSION COMPARISON")
    print("=" * 85)

    print(
        f"{'Configuration':27} "
        f"{'Precision@5':>13} "
        f"{'Recall@5':>11} "
        f"{'MRR':>9}"
    )

    for name, evaluations in results.items():
        mean_precision = sum(
            item["precision"] for item in evaluations
        ) / len(evaluations)

        mean_recall = sum(
            item["recall"] for item in evaluations
        ) / len(evaluations)

        mean_mrr = sum(
            item["mrr"] for item in evaluations
        ) / len(evaluations)

        print(
            f"{name:27} "
            f"{mean_precision:>13.2f} "
            f"{mean_recall:>11.2f} "
            f"{mean_mrr:>9.2f}"
        )

    print("\nEXPERIMENT COMPLETE")
    print("Production retrieval code was not modified.")


if __name__ == "__main__":
    main()
