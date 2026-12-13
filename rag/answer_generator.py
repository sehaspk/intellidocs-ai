
import json
import re

import ollama

from rag.retriever import search_documents
from rag.vector_store import DEFAULT_WORKSPACE_ID


# ============================================================
# CONFIGURATION
# ============================================================

NOT_FOUND_MESSAGE = (
    "The information was not found in the uploaded documents."
)

MODEL_NAME = "qwen2.5:1.5b"

MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARS = 1500

MAX_QUESTION_CHARS = 5000
MAX_CONTEXT_CHARS = 20000

# Keep retry testing disabled in normal operation.
ENABLE_RETRY_TEST = False
_retry_test_failure_triggered = False


# ============================================================
# RESPONSE HELPERS
# ============================================================

def get_field(value, field, default=None):
    """Safely read a field from a dictionary or an object."""

    if isinstance(value, dict):
        return value.get(field, default)

    return getattr(value, field, default)


def prepare_error_message(error):
    """Convert model errors into useful, readable messages."""

    error_name = type(error).__name__
    error_text = str(error).lower()

    if (
        "connection" in error_name.lower()
        or "connection refused" in error_text
        or "failed to connect" in error_text
        or "actively refused" in error_text
        or ("localhost" in error_text and "connect" in error_text)
    ):
        return (
            "Cannot connect to Ollama. "
            "Please make sure Ollama is running and try again."
        )

    if (
        "timeout" in error_name.lower()
        or "timed out" in error_text
    ):
        return (
            "Ollama took too long to respond. "
            "Please try again."
        )

    if (
        "not found" in error_text
        and MODEL_NAME.lower() in error_text
    ):
        return (
            f"The AI model '{MODEL_NAME}' is not installed. "
            f"Run: ollama pull {MODEL_NAME}"
        )

    return (
        "The AI model could not generate an answer. "
        "Please try again."
    )


# ============================================================
# CONVERSATION HISTORY
# ============================================================

def prepare_history(chat_history):
    """Validate and limit conversation history."""

    if not isinstance(chat_history, list):
        return []

    prepared = []

    for message in chat_history[-MAX_HISTORY_MESSAGES:]:

        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content", "")

        if role not in ("user", "assistant"):
            continue

        if not isinstance(content, str) or not content.strip():
            continue

        prepared.append({
            "role": role,
            "content": content.strip()[:MAX_HISTORY_CHARS]
        })

    return prepared


def build_retrieval_query(question, history):
    """Include the previous user question for follow-up queries."""

    previous_user_questions = [
        message["content"]
        for message in history
        if message["role"] == "user"
    ]

    if not previous_user_questions:
        return question

    previous_question = previous_user_questions[-1]

    return (
        f"Previous question: {previous_question}\n"
        f"Current question: {question}"
    )


# ============================================================
# DOCUMENT RETRIEVAL
# ============================================================

def retrieve_evidence(
    retrieval_query,
    source_name,
    document_id,
    workspace_id
):
    """Retrieve document evidence safely."""

    try:
        results = search_documents(
            retrieval_query,
            n_results=5,
            source_name=source_name,
            document_id=document_id,
            workspace_id=workspace_id
        )

    except Exception as error:
        raise RuntimeError(
            "Document retrieval failed. "
            "Please check the document database and try again."
        ) from error

    if not isinstance(results, dict):
        raise RuntimeError(
            "Document retrieval returned an invalid response."
        )

    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []

    if not isinstance(documents, list):
        raise RuntimeError(
            "Document retrieval returned invalid document data."
        )

    if not isinstance(metadatas, list):
        metadatas = []

    if documents and isinstance(documents[0], list):
        documents = documents[0]

    if metadatas and isinstance(metadatas[0], list):
        metadatas = metadatas[0]

    return documents, metadatas


# ============================================================
# SOURCE REFERENCE HELPERS
# ============================================================

def normalize_source_reference(reference):
    """Normalize a source reference without inventing page numbers."""

    if not isinstance(reference, dict):
        return None

    source = reference.get("source")

    if not isinstance(source, str) or not source.strip():
        return None

    result = {
        "source": source.strip()
    }

    page = reference.get("page")

    # Zero and None do not represent valid page references.
    if page not in (None, 0, "0", ""):
        result["page"] = page

    document_id = reference.get("document_id")

    if (
        isinstance(document_id, str)
        and document_id.strip()
    ):
        result["document_id"] = document_id.strip()

    return result


def add_unique_source(reference, sources, seen_sources):
    """Add a source reference only once."""

    normalized = normalize_source_reference(reference)

    if normalized is None:
        return

    key = (
        normalized.get("source"),
        normalized.get("page"),
        normalized.get("document_id")
    )

    if key not in seen_sources:
        seen_sources.add(key)
        sources.append(normalized)


# ============================================================
# EVIDENCE PREPARATION
# ============================================================

def prepare_evidence(documents, metadatas):
    """
    Prepare model context and retain passage-level source metadata.

    Duplicate source references are preserved for later verification.
    """

    context_parts = []
    evidence_items = []

    for index, document in enumerate(documents):

        if not isinstance(document, str) or not document.strip():
            continue

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        )

        if not isinstance(metadata, dict):
            metadata = {}

        source = metadata.get(
            "source",
            "Unknown document"
        )

        page = metadata.get("page")

        document_id_value = metadata.get(
            "document_id",
            "Unknown document ID"
        )

        passage_id = len(evidence_items) + 1

        page_text = (
            str(page)
            if page not in (None, 0, "0", "")
            else "Not available"
        )

        passage_context = (
            f"PASSAGE {passage_id}:\n"
            f"Source: {source}\n"
            f"Page: {page_text}\n"
            f"Evidence:\n{document.strip()}"
        )

        # Respect the context limit without cutting a passage in half.
        separator = "\n\n" if context_parts else ""
        remaining = MAX_CONTEXT_CHARS - (
            sum(len(part) for part in context_parts)
            + len(separator)
        )

        if len(passage_context) > remaining:
            break

        context_parts.append(passage_context)

        evidence_items.append({
            "passage_id": passage_id,
            "text": document.strip(),
            "source": source,
            "page": page,
            "document_id": document_id_value,
            "duplicate_sources": metadata.get(
                "duplicate_sources",
                []
            )
        })

    context = "\n\n".join(context_parts)

    return context, evidence_items


# ============================================================
# AI ANSWER GENERATION
# ============================================================

def generate_model_answer(messages):
    """Generate an answer using Ollama."""

    global _retry_test_failure_triggered

    if (
        ENABLE_RETRY_TEST
        and not _retry_test_failure_triggered
    ):
        _retry_test_failure_triggered = True

        raise RuntimeError(
            "TEST MODE: The first answer-generation attempt "
            "was deliberately interrupted. Click Retry Answer "
            "to test recovery."
        )

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            options={
                "temperature": 0,
                "num_predict": 350
            }
        )

    except Exception as error:
        message = prepare_error_message(error)
        raise RuntimeError(message) from error

    if response is None:
        raise RuntimeError(
            "Ollama returned an empty response. "
            "Please try again."
        )

    response_message = get_field(
        response,
        "message"
    )

    if response_message is None:
        raise RuntimeError(
            "Ollama returned an invalid response. "
            "Please try again."
        )

    answer = get_field(
        response_message,
        "content",
        ""
    )

    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError(
            "The AI model returned an empty answer. "
            "Please try asking again."
        )

    return answer.strip()


# ============================================================
# SOURCE EVIDENCE VERIFICATION
# ============================================================

def verify_supporting_passages(question, answer, evidence_items):
    """
    Ask the model to identify passages that directly support the answer.

    Only valid passage IDs returned by the verifier are accepted.
    """

    if not evidence_items:
        return set()

    passages = []

    for item in evidence_items:
        passages.append(
            f"PASSAGE {item['passage_id']}:\n"
            f"{item['text']}"
        )

    verification_prompt = f"""
You are verifying document evidence for IntelliDocs AI.

Your task is to identify which passages DIRECTLY support
the factual statements in the proposed answer.

QUESTION:
{question}

PROPOSED ANSWER:
{answer}

DOCUMENT PASSAGES:
{chr(10).join(passages)}

STRICT RULES:

1. A passage supports the answer only if it contains factual
   information that directly establishes at least one important
   claim in the proposed answer.

2. A passage is NOT supporting evidence merely because it
   discusses the same broad topic or shares a few words.

3. General background information is not enough.

4. Do not use outside knowledge.

5. Do not select a passage based on its filename.

6. A passage may support only part of the answer. Select it
   if it directly establishes at least one important claim.

7. Return only passage IDs that genuinely support the answer.

Return ONLY valid JSON in this exact structure:

{{"supporting_passages": [1, 2]}}

If no passages support the answer, return:

{{"supporting_passages": []}}
"""

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": verification_prompt
                }
            ],
            format="json",
            options={
                "temperature": 0,
                "num_predict": 100
            }
        )

    except Exception as error:
        message = prepare_error_message(error)

        raise RuntimeError(
            "The answer was generated, but its source references "
            f"could not be verified. {message}"
        ) from error

    response_message = get_field(response, "message")

    raw_result = get_field(
        response_message,
        "content",
        ""
    )

    if not isinstance(raw_result, str) or not raw_result.strip():
        raise RuntimeError(
            "Source verification returned an empty response. "
            "Please retry the question."
        )

    try:
        result = json.loads(raw_result)

    except json.JSONDecodeError:
        # Allow a JSON object surrounded by incidental model text.
        match = re.search(
            r"\{[\s\S]*\}",
            raw_result
        )

        if not match:
            raise RuntimeError(
                "Source verification returned invalid JSON. "
                "Please retry the question."
            )

        try:
            result = json.loads(match.group(0))

        except json.JSONDecodeError as error:
            raise RuntimeError(
                "Source verification returned invalid JSON. "
                "Please retry the question."
            ) from error

    if not isinstance(result, dict):
        raise RuntimeError(
            "Source verification returned an invalid structure."
        )

    passage_ids = result.get("supporting_passages")

    if not isinstance(passage_ids, list):
        raise RuntimeError(
            "Source verification did not return passage IDs."
        )

    valid_ids = {
        item["passage_id"]
        for item in evidence_items
    }

    verified_ids = set()

    for passage_id in passage_ids:

        # Reject booleans, strings, and unknown passage IDs.
        if (
            isinstance(passage_id, int)
            and not isinstance(passage_id, bool)
            and passage_id in valid_ids
        ):
            verified_ids.add(passage_id)

    return verified_ids


# ============================================================
# BUILD VERIFIED SOURCE REFERENCES
# ============================================================

def build_verified_sources(evidence_items, verified_ids):
    """Return references only for verified passages."""

    sources = []
    seen_sources = set()

    for item in evidence_items:

        if item["passage_id"] not in verified_ids:
            continue

        primary_reference = {
            "source": item["source"],
            "page": item["page"],
            "document_id": item["document_id"]
        }

        add_unique_source(
            primary_reference,
            sources,
            seen_sources
        )

        duplicate_sources = item.get(
            "duplicate_sources",
            []
        )

        if not isinstance(duplicate_sources, list):
            continue

        for duplicate in duplicate_sources:

            add_unique_source(
                duplicate,
                sources,
                seen_sources
            )

    return sources


# ============================================================
# MAIN ANSWER GENERATOR
# ============================================================

def generate_answer(
    question,
    source_name=None,
    document_id=None,
    chat_history=None,
    workspace_id=DEFAULT_WORKSPACE_ID
):
    """
    Generate a document-grounded answer with verified source references.

    Returns:
        {
            "answer": str,
            "sources": list
        }
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(
            f"Question is too long. "
            f"Maximum length is {MAX_QUESTION_CHARS} characters."
        )

    if (
        not isinstance(workspace_id, str)
        or not workspace_id.strip()
    ):
        raise ValueError("A valid workspace ID is required.")

    workspace_id = workspace_id.strip()

    history = prepare_history(chat_history)

    retrieval_query = build_retrieval_query(
        question,
        history
    )

    documents, metadatas = retrieve_evidence(
        retrieval_query=retrieval_query,
        source_name=source_name,
        document_id=document_id,
        workspace_id=workspace_id
    )

    if not documents:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": []
        }

    context, evidence_items = prepare_evidence(
        documents,
        metadatas
    )

    if not context.strip() or not evidence_items:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": []
        }

    system_prompt = f"""
You are IntelliDocs AI, a document question-answering assistant.

Answer the user's question using ONLY the supplied document evidence.

RULES:
1. Use only facts explicitly supported by the passages.
2. Never treat previous AI answers as factual evidence.
3. Use conversation history only to understand follow-up questions.
4. Do not use outside knowledge or assumptions.
5. Do not invent facts, statistics, examples, or recommendations.
6. Answer the exact current question.
7. Include important relevant details without repetition.
8. Do not combine facts from different documents as if
   they came from the same document.
9. If the passages do not contain an answer, respond exactly:
   "{NOT_FOUND_MESSAGE}"
10. Do not generate page numbers or citations.
11. Do not add general knowledge to make the answer longer.

STYLE:
- Start with a direct answer.
- Use clear professional language.
- Use numbered steps for documented sequences.
- Use bullet points when helpful.
- Keep the answer concise.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    messages.extend(history)

    messages.append({
        "role": "user",
        "content": f"""
DOCUMENT EVIDENCE:

{context}

CURRENT QUESTION:

{question}

Answer the current question using the supplied evidence.
Use conversation history only to understand its context.

ANSWER:
"""
    })

    answer = generate_model_answer(messages)

    if NOT_FOUND_MESSAGE.lower() in answer.lower():
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": []
        }

    verified_ids = verify_supporting_passages(
        question,
        answer,
        evidence_items
    )

    sources = build_verified_sources(
        evidence_items,
        verified_ids
    )

    return {
        "answer": answer,
        "sources": sources
    }
