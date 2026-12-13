
import json
import ollama

from rag.vector_store import (
    collection,
    DEFAULT_WORKSPACE_ID
)


# ==================================================
# CONFIGURATION
# ==================================================

MODEL_NAME = "qwen2.5:1.5b"

BATCH_SIZE = 4


# ==================================================
# 1. RETRIEVE DOCUMENT CHUNKS
# ==================================================

def get_document_chunks(
    document_id,
    workspace_id=DEFAULT_WORKSPACE_ID
):
    """
    Retrieve all chunks belonging to one document
    inside the specified workspace.
    """

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("A valid document ID is required.")

    if not isinstance(workspace_id, str) or not workspace_id.strip():
        raise ValueError("A valid workspace ID is required.")

    records = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"]
    )

    chunks = []

    documents = records.get("documents") or []
    metadatas = records.get("metadatas") or []
    ids = records.get("ids") or []

    for index, chunk in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        # Legacy records without workspace metadata
        # belong to the default workspace.
        record_workspace = metadata.get(
            "workspace_id",
            DEFAULT_WORKSPACE_ID
        )

        if record_workspace != workspace_id:
            continue

        chunks.append({
            "id": (
                ids[index]
                if index < len(ids)
                else str(index)
            ),
            "text": chunk,
            "page": metadata.get("page", 0)
        })

    if not chunks:
        raise ValueError(
            f"No indexed document found with ID '{document_id}' "
            f"in workspace '{workspace_id}'."
        )

    # Keep chunks in document page order.
    chunks.sort(
        key=lambda item: (
            item["page"],
            item["id"]
        )
    )

    return chunks


# ==================================================
# 2. SUMMARIZE INDIVIDUAL BATCHES
# ==================================================

def summarize_batch(chunks):
    """Generate a concise summary of a group of chunks."""

    context_parts = []

    for chunk in chunks:

        context_parts.append(
            f"Page {chunk['page']}:\n{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are IntelliDocs AI, a professional document analysis assistant.

Summarize the following document content.

RULES:
1. Use ONLY the provided document content.
2. Do not invent information.
3. Preserve important facts and technical details.
4. Identify important points and topics.
5. Avoid unnecessary repetition.
6. Write in clear professional language.
7. Keep the summary concise.

DOCUMENT CONTENT:

{context}

Provide the summary and important information.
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

    return response["message"]["content"].strip()


# ==================================================
# 3. GENERATE FINAL DOCUMENT SUMMARY
# ==================================================

def generate_final_summary(batch_summaries):
    """Combine batch summaries into a structured document summary."""

    combined_context = "\n\n".join(
        [
            f"SECTION {index + 1}:\n{summary}"
            for index, summary in enumerate(batch_summaries)
        ]
    )

    prompt = f"""
You are IntelliDocs AI, an intelligent document analysis system.

Create a final structured summary using ONLY the information
provided below.

Return valid JSON with exactly these four keys:

{{
    "summary": "A clear overview of the entire document.",
    "key_points": [
        "Important point 1",
        "Important point 2"
    ],
    "important_topics": [
        "Topic 1",
        "Topic 2"
    ],
    "conclusion": "The main conclusion of the document."
}}

STRICT RULES:
1. Do not invent facts.
2. Do not use outside knowledge.
3. Combine repeated information.
4. Preserve important technical details.
5. Keep the summary understandable.
6. Return valid JSON only.
7. Do not include Markdown code fences.

DOCUMENT SUMMARIES:

{combined_context}
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        format="json"
    )

    raw_output = response["message"]["content"].strip()

    try:
        result = json.loads(raw_output)

    except json.JSONDecodeError:

        raise ValueError(
            "The AI returned an invalid summary format. "
            "Please try again."
        )

    required_keys = [
        "summary",
        "key_points",
        "important_topics",
        "conclusion"
    ]

    for key in required_keys:

        if key not in result:
            raise ValueError(
                f"The generated summary is missing: {key}"
            )

    if not isinstance(result["key_points"], list):
        raise ValueError("Invalid key points format.")

    if not isinstance(result["important_topics"], list):
        raise ValueError("Invalid important topics format.")

    return result


# ==================================================
# 4. MAIN SUMMARIZATION FUNCTION
# ==================================================

def summarize_document(
    document_id,
    workspace_id=DEFAULT_WORKSPACE_ID
):
    """
    Generate a complete structured summary for a document
    inside the specified workspace.
    """

    chunks = get_document_chunks(
        document_id,
        workspace_id=workspace_id
    )

    batch_summaries = []

    # Process chunks in smaller batches.
    total_batches = (
        len(chunks) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        batch_summary = summarize_batch(batch)

        batch_summaries.append(batch_summary)

        print(
            f"Summarized batch "
            f"{len(batch_summaries)} of {total_batches}"
        )

    # Combine all batch summaries.
    final_summary = generate_final_summary(
        batch_summaries
    )

    return {
        "document_id": document_id,
        "workspace_id": workspace_id,
        "total_chunks": len(chunks),
        "summary": final_summary["summary"],
        "key_points": final_summary["key_points"],
        "important_topics": final_summary["important_topics"],
        "conclusion": final_summary["conclusion"]
    }
