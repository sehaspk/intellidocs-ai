
import difflib
import re
import unicodedata

import ollama

from rag.retriever import search_documents
from rag.vector_store import (
    get_document_stats,
    collection,
    DEFAULT_WORKSPACE_ID
)


MODEL_NAME = "qwen2.5:1.5b"

NEAR_DUPLICATE_THRESHOLD = 0.95

DEFAULT_COMPARISON_QUERY = """
Compare the main topics, important information, responsibilities,
processes, recommendations, and conclusions in these documents.
Identify similarities and differences.
"""


def normalize_document_text(text):
    """Normalize document text before comparing it."""

    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def get_complete_document_text(
    document_id,
    workspace_id=DEFAULT_WORKSPACE_ID
):
    """
    Retrieve all chunks belonging to a document
    inside the specified workspace.
    """

    records = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"]
    )

    documents = records.get("documents") or []
    metadatas = records.get("metadatas") or []
    ids = records.get("ids") or []

    combined_records = []

    for index, content in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        # Legacy records without workspace metadata belong
        # to the default workspace.
        record_workspace = metadata.get(
            "workspace_id",
            DEFAULT_WORKSPACE_ID
        )

        if record_workspace != workspace_id:
            continue

        record_id = (
            ids[index]
            if index < len(ids)
            else str(index)
        )

        page = metadata.get("page", 0)

        match = re.search(r"_(\d+)$", record_id)

        chunk_index = (
            int(match.group(1))
            if match
            else index
        )

        combined_records.append({
            "page": page if page is not None else 0,
            "chunk_index": chunk_index,
            "content": content or ""
        })

    combined_records.sort(
        key=lambda item: (
            item["page"],
            item["chunk_index"]
        )
    )

    return "\n".join(
        item["content"]
        for item in combined_records
    )


def calculate_document_similarity(
    document_text_1,
    document_text_2
):
    """Calculate whole-document similarity."""

    text_1 = normalize_document_text(document_text_1)
    text_2 = normalize_document_text(document_text_2)

    if not text_1 or not text_2:
        raise ValueError(
            "Cannot compare documents with empty content."
        )

    if text_1 == text_2:
        return {
            "similarity_percentage": 100.0,
            "is_exact_duplicate": True,
            "classification": "Exact duplicate"
        }

    similarity = difflib.SequenceMatcher(
        None,
        text_1,
        text_2,
        autojunk=True
    ).ratio()

    percentage = round(similarity * 100, 2)

    if similarity >= NEAR_DUPLICATE_THRESHOLD:
        classification = "Near duplicate"
    elif similarity >= 0.75:
        classification = "Highly similar"
    elif similarity >= 0.40:
        classification = "Partially similar"
    else:
        classification = "Substantially different"

    return {
        "similarity_percentage": percentage,
        "is_exact_duplicate": False,
        "classification": classification
    }


def extract_results(results):
    """Extract retrieved documents and metadata safely."""

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    return (
        documents[0] if documents else [],
        metadatas[0] if metadatas else []
    )


def prepare_evidence(
    documents,
    metadatas,
    prefix,
    evidence,
    context
):
    """Create Python-managed evidence references."""

    for index, content in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        evidence_id = f"{prefix}-E{index + 1}"

        source = metadata.get(
            "source",
            "Unknown document"
        )

        page = metadata.get("page", 0)

        doc_id = metadata.get(
            "document_id",
            "Unknown"
        )

        evidence_item = {
            "evidence_id": evidence_id,
            "source": source,
            "page": page,
            "document_id": doc_id,
            "content": content
        }

        evidence.append(evidence_item)

        context.append(
            f"""
Evidence ID: {evidence_id}
Source: {source}
Page: {page}
Content:
{content}
"""
        )


def build_evidence_references(evidence):
    """Generate evidence references using Python."""

    lines = [
        "",
        "",
        "## Retrieved Evidence References",
        "",
        "These passages were retrieved for this comparison.",
        "They are document-level evidence references, not",
        "individually verified citations for every AI-generated claim.",
        ""
    ]

    for item in evidence:
        lines.append(
            f"- [{item['evidence_id']}] "
            f"{item['source']} | Page {item['page']} "
            f"| Document ID: {item['document_id']}"
        )

    return "\n".join(lines)


def compare_documents(
    document_id_1,
    document_id_2,
    comparison_query=None,
    workspace_id=DEFAULT_WORKSPACE_ID
):
    """
    Compare two documents inside one workspace
    using whole-document similarity and RAG evidence.
    """

    # --------------------------------------------------
    # 1. Validate inputs
    # --------------------------------------------------

    if (
        not isinstance(document_id_1, str)
        or not document_id_1.strip()
    ):
        raise ValueError("First document ID is required.")

    if (
        not isinstance(document_id_2, str)
        or not document_id_2.strip()
    ):
        raise ValueError("Second document ID is required.")

    if document_id_1 == document_id_2:
        raise ValueError(
            "Please select two different documents."
        )

    if (
        not isinstance(workspace_id, str)
        or not workspace_id.strip()
    ):
        raise ValueError("A valid workspace ID is required.")

    if comparison_query is not None:
        if (
            not isinstance(comparison_query, str)
            or not comparison_query.strip()
        ):
            raise ValueError(
                "Comparison query cannot be empty."
            )

    # --------------------------------------------------
    # 2. Check documents inside the selected workspace
    # --------------------------------------------------

    document_1 = get_document_stats(
        document_id_1,
        workspace_id=workspace_id
    )

    document_2 = get_document_stats(
        document_id_2,
        workspace_id=workspace_id
    )

    if document_1 is None:
        raise ValueError(
            f"Document not found in this workspace: {document_id_1}"
        )

    if document_2 is None:
        raise ValueError(
            f"Document not found in this workspace: {document_id_2}"
        )

    # --------------------------------------------------
    # 3. Retrieve complete document contents
    # --------------------------------------------------

    full_text_1 = get_complete_document_text(
        document_id_1,
        workspace_id=workspace_id
    )

    full_text_2 = get_complete_document_text(
        document_id_2,
        workspace_id=workspace_id
    )

    if not full_text_1:
        raise ValueError(
            f"No stored content found in {document_1['source']}."
        )

    if not full_text_2:
        raise ValueError(
            f"No stored content found in {document_2['source']}."
        )

    # --------------------------------------------------
    # 4. Calculate whole-document similarity
    # --------------------------------------------------

    similarity_result = calculate_document_similarity(
        full_text_1,
        full_text_2
    )

    similarity_percentage = similarity_result[
        "similarity_percentage"
    ]

    classification = similarity_result[
        "classification"
    ]

    # --------------------------------------------------
    # 5. Retrieve evidence inside the same workspace
    # --------------------------------------------------

    query = comparison_query or DEFAULT_COMPARISON_QUERY

    results_1 = search_documents(
        query,
        n_results=5,
        document_id=document_id_1,
        workspace_id=workspace_id
    )

    results_2 = search_documents(
        query,
        n_results=5,
        document_id=document_id_2,
        workspace_id=workspace_id
    )

    documents_1, metadata_1 = extract_results(results_1)
    documents_2, metadata_2 = extract_results(results_2)

    if not documents_1:
        raise ValueError(
            f"No searchable content found in {document_1['source']}."
        )

    if not documents_2:
        raise ValueError(
            f"No searchable content found in {document_2['source']}."
        )

    # --------------------------------------------------
    # 6. Create evidence references
    # --------------------------------------------------

    evidence = []
    context_1 = []
    context_2 = []

    prepare_evidence(
        documents_1,
        metadata_1,
        "D1",
        evidence,
        context_1
    )

    prepare_evidence(
        documents_2,
        metadata_2,
        "D2",
        evidence,
        context_2
    )

    # --------------------------------------------------
    # 7. Generate comparison
    # --------------------------------------------------

    if similarity_result["is_exact_duplicate"]:

        answer = f"""
## Overview

The documents **{document_1['source']}** and
**{document_2['source']}** contain identical text
after normalization.

## Similarities

Both documents contain the same extracted content,
including their topics, sections, information,
recommendations, and references.

## Differences

No textual differences were detected after
normalization.

## Important Observations

The similarity calculation compared the complete
stored document text, not just the retrieved passages.

The documents may have different filenames or
document IDs, but their normalized extracted text
is identical.

## Conclusion

These documents are exact textual duplicates based
on the content currently stored in IntelliDocs AI.
"""

    else:

        prompt = f"""
You are IntelliDocs AI, an evidence-based
document comparison assistant.

WHOLE-DOCUMENT ANALYSIS:

The complete stored documents have a calculated
text similarity of {similarity_percentage}%.

Classification: {classification}

DOCUMENT 1: {document_1['source']}

{''.join(context_1)}

DOCUMENT 2: {document_2['source']}

{''.join(context_2)}

COMPARISON REQUEST:

{query}

STRICT RULES:

1. Use only the supplied retrieved passages
   when making factual claims.
2. The similarity percentage is calculated from
   the complete stored document text.
3. Do not interpret similarity percentage as
   proof that every section is identical.
4. Identify only differences supported by the
   supplied passages.
5. Do not invent missing information.
6. Do not force differences.
7. If the supplied passages are similar,
   clearly state that.
8. If evidence is insufficient, say so.
9. Do not claim that an entire document lacks
   information based only on retrieved passages.
10. Do not generate source citations.
    Python will attach evidence references.

Use this structure:

## Overview

## Similarities

## Differences

## Important Observations

## Conclusion
"""

        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        answer = response["message"]["content"].strip()

    # --------------------------------------------------
    # 8. Attach evidence references
    # --------------------------------------------------

    final_answer = (
        answer
        + build_evidence_references(evidence)
    )

    # --------------------------------------------------
    # 9. Validate evidence mapping
    # --------------------------------------------------

    mapped_evidence = [
        item
        for item in evidence
        if (
            item["evidence_id"]
            and item["source"] != "Unknown document"
            and item["document_id"] != "Unknown"
        )
    ]

    all_evidence_mapped = (
        len(evidence) > 0
        and len(mapped_evidence) == len(evidence)
    )

    if all_evidence_mapped:
        status = (
            "PASSED: All retrieved evidence "
            "has valid source metadata."
        )
    else:
        status = (
            "FAILED: Some evidence is missing "
            "source metadata."
        )

    # --------------------------------------------------
    # 10. Return comparison results
    # --------------------------------------------------

    return {
        "answer": final_answer,

        "document_similarity": similarity_result,

        "sources": mapped_evidence,

        "evidence": evidence,

        "citation_validation": {
            "total_evidence": len(evidence),
            "mapped_evidence": len(mapped_evidence),
            "all_evidence_mapped": all_evidence_mapped,
            "status": status,
            "scope": (
                "Document-level evidence mapping, "
                "not claim-level semantic verification."
            )
        },

        "compared_documents": [
            document_1,
            document_2
        ]
    }
