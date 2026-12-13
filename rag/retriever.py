
import math
import re
import hashlib
import unicodedata

from collections import Counter, defaultdict

from rag.embedding_generator import generate_embeddings
from rag.vector_store import (
    collection,
    DEFAULT_WORKSPACE_ID
)
from rag.responsibility_scope import reformulate_query


BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text or "")
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_text_hash(text):
    normalized = normalize_text(text)
    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def tokenize(text):
    return re.findall(
        r"\b[a-zA-Z0-9_]+\b",
        (text or "").lower()
    )


def calculate_bm25_scores(query, documents):
    query_tokens = tokenize(query)

    if not query_tokens or not documents:
        return []

    tokenized_documents = [
        tokenize(document)
        for document in documents
    ]

    total_documents = len(tokenized_documents)

    document_lengths = [
        len(tokens)
        for tokens in tokenized_documents
    ]

    average_length = (
        sum(document_lengths) / total_documents
        if total_documents
        else 0
    )

    document_frequencies = Counter()

    for tokens in tokenized_documents:
        document_frequencies.update(set(tokens))

    scores = []

    for index, tokens in enumerate(tokenized_documents):
        term_frequencies = Counter(tokens)
        document_length = document_lengths[index]
        score = 0.0

        for term in query_tokens:
            frequency = term_frequencies.get(term, 0)

            if frequency == 0:
                continue

            document_frequency = document_frequencies[term]

            inverse_document_frequency = math.log(
                1 + (
                    total_documents - document_frequency + 0.5
                ) / (
                    document_frequency + 0.5
                )
            )

            length_normalization = (
                1 - BM25_B
                + BM25_B * (
                    document_length / average_length
                    if average_length > 0
                    else 0
                )
            )

            score += (
                inverse_document_frequency
                * frequency
                * (BM25_K1 + 1)
                / (
                    frequency
                    + BM25_K1 * length_normalization
                )
            )

        scores.append(score)

    return scores


def reciprocal_rank_fusion(
    semantic_results,
    keyword_results
):
    fused_scores = defaultdict(float)
    result_records = {}

    for rank, record in enumerate(semantic_results, start=1):
        record_id = record["id"]
        fused_scores[record_id] += 1 / (RRF_K + rank)
        result_records[record_id] = record

    for rank, record in enumerate(keyword_results, start=1):
        record_id = record["id"]
        fused_scores[record_id] += 1 / (RRF_K + rank)
        result_records[record_id] = record

    ranked_results = []

    for record_id, score in fused_scores.items():
        record = result_records[record_id].copy()
        record["rrf_score"] = score
        ranked_results.append(record)

    ranked_results.sort(
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return ranked_results


def remove_cross_document_duplicates(results):
    unique_results = []
    seen_hashes = {}

    for record in results:
        document = record.get("document", "")
        metadata = record.get("metadata") or {}

        content_hash = get_text_hash(document)

        document_id = metadata.get(
            "document_id",
            "unknown"
        )

        source_reference = {
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page", 0),
            "document_id": document_id
        }

        existing_index = seen_hashes.get(content_hash)

        if existing_index is None:
            updated_record = record.copy()
            updated_metadata = metadata.copy()
            updated_metadata["duplicate_sources"] = []
            updated_record["metadata"] = updated_metadata

            unique_results.append(updated_record)
            seen_hashes[content_hash] = len(unique_results) - 1
            continue

        existing_record = unique_results[existing_index]
        existing_metadata = existing_record["metadata"]

        existing_document_id = existing_metadata.get(
            "document_id",
            "unknown"
        )

        if existing_document_id == document_id:
            unique_results.append(record)
            continue

        duplicate_sources = existing_metadata.get(
            "duplicate_sources",
            []
        )

        if source_reference not in duplicate_sources:
            duplicate_sources.append(source_reference)

        existing_metadata["duplicate_sources"] = duplicate_sources

    return unique_results


def search_documents(
    query,
    n_results=3,
    source_name=None,
    document_id=None,
    workspace_id=DEFAULT_WORKSPACE_ID
):
    """
    Hybrid retrieval restricted to the selected workspace.

    Existing documents without workspace metadata are assigned
    to the default workspace for backward compatibility.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if (
        not isinstance(n_results, int)
        or isinstance(n_results, bool)
        or n_results <= 0
    ):
        raise ValueError("n_results must be a positive integer.")

    if (
        not isinstance(workspace_id, str)
        or not workspace_id.strip()
    ):
        raise ValueError("A valid workspace ID is required.")

    workspace_id = workspace_id.strip()

    if collection.count() == 0:
        return {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    query = reformulate_query(query.strip())

    records = collection.get(
        include=["documents", "metadatas"]
    )

    all_ids = records.get("ids") or []
    all_documents = records.get("documents") or []
    all_metadatas = records.get("metadatas") or []

    corpus = []

    for index, document in enumerate(all_documents):
        if not document:
            continue

        metadata = (
            all_metadatas[index]
            if index < len(all_metadatas)
            else {}
        ) or {}

        record_id = all_ids[index]

        record_workspace = metadata.get(
            "workspace_id",
            DEFAULT_WORKSPACE_ID
        )

        if record_workspace != workspace_id:
            continue

        if source_name and metadata.get("source") != source_name:
            continue

        if document_id and metadata.get("document_id") != document_id:
            continue

        corpus.append({
            "id": record_id,
            "document": document,
            "metadata": metadata
        })

    if not corpus:
        return {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    document_groups = defaultdict(list)

    for record in corpus:
        current_document_id = record["metadata"].get(
            "document_id"
        )

        group_key = (
            current_document_id
            if current_document_id
            else "__documents_without_id__"
        )

        document_groups[group_key].append(record)

    query_embedding = generate_embeddings(
        [query]
    ).tolist()

    combined_results = []

    for current_id in sorted(document_groups):
        group_records = document_groups[current_id]

        group_ids = {
            record["id"]
            for record in group_records
        }

        if current_id != "__documents_without_id__":
            filters = [
                {"document_id": current_id},
                {"workspace_id": workspace_id}
            ]

            if source_name:
                filters.append({"source": source_name})

            where_filter = (
                filters[0]
                if len(filters) == 1
                else {"$and": filters}
            )

            semantic_data = collection.query(
                query_embeddings=query_embedding,
                n_results=min(n_results, len(group_records)),
                where=where_filter,
                include=[
                    "documents",
                    "metadatas",
                    "distances"
                ]
            )

        else:
            # Older records without document IDs are handled
            # through the already workspace-filtered corpus.
            semantic_results = []
            semantic_data = None

        if semantic_data is not None:
            semantic_ids = semantic_data.get("ids") or [[]]
            semantic_documents = semantic_data.get("documents") or [[]]
            semantic_metadatas = semantic_data.get("metadatas") or [[]]
            semantic_distances = semantic_data.get("distances") or [[]]

            semantic_ids = semantic_ids[0] if semantic_ids else []
            semantic_documents = semantic_documents[0] if semantic_documents else []
            semantic_metadatas = semantic_metadatas[0] if semantic_metadatas else []
            semantic_distances = semantic_distances[0] if semantic_distances else []

            semantic_results = []

            for index, record_id in enumerate(semantic_ids):
                if record_id not in group_ids:
                    continue

                semantic_results.append({
                    "id": record_id,
                    "document": semantic_documents[index],
                    "metadata": (
                        semantic_metadatas[index]
                        if index < len(semantic_metadatas)
                        else {}
                    ) or {},
                    "semantic_distance": (
                        semantic_distances[index]
                        if index < len(semantic_distances)
                        else None
                    )
                })

        else:
            semantic_results = []

        group_documents = [
            record["document"]
            for record in group_records
        ]

        bm25_scores = calculate_bm25_scores(
            query,
            group_documents
        )

        keyword_results = []

        for index, score in enumerate(bm25_scores):
            if score <= 0:
                continue

            record = group_records[index]

            keyword_results.append({
                "id": record["id"],
                "document": record["document"],
                "metadata": record["metadata"],
                "semantic_distance": None,
                "bm25_score": score
            })

        keyword_results.sort(
            key=lambda item: item["bm25_score"],
            reverse=True
        )

        keyword_results = keyword_results[:n_results]

        fused_results = reciprocal_rank_fusion(
            semantic_results,
            keyword_results
        )

        combined_results.extend(fused_results)

    combined_results.sort(
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    if not document_id and not source_name:
        combined_results = remove_cross_document_duplicates(
            combined_results
        )

    combined_results = combined_results[:n_results]

    return {
        "documents": [[
            item["document"]
            for item in combined_results
        ]],
        "metadatas": [[
            item["metadata"]
            for item in combined_results
        ]],
        "distances": [[
            1 / item["rrf_score"]
            for item in combined_results
        ]]
    }
