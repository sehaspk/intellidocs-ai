
import re
import hashlib
import chromadb

from rag.embedding_generator import generate_embeddings


# ==================================================
# 1. CHROMADB CONFIGURATION
# ==================================================

client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = client.get_or_create_collection(
    name="intellidocs_documents"
)

DEFAULT_WORKSPACE_ID = "default"


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def validate_id(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"A valid {label} is required.")

    return value.strip()


def create_safe_id(value):
    """Create a ChromaDB-safe ID component."""
    safe_value = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        value
    )

    # Hash prevents collisions between differently written IDs
    # that become identical after sanitization.
    digest = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:12]

    return f"{safe_value}_{digest}"


# ==================================================
# 3. LEGACY DOCUMENT MIGRATION
# ==================================================

def migrate_legacy_workspace_metadata():
    """
    Assign existing documents without workspace metadata
    to the default workspace.

    Existing document IDs, chunks and embeddings are preserved.
    """

    records = collection.get(
        include=["metadatas"]
    )

    ids_to_update = []
    metadata_to_update = []

    for record_id, metadata in zip(
        records["ids"],
        records["metadatas"]
    ):
        if not metadata:
            continue

        if "workspace_id" not in metadata:
            updated_metadata = metadata.copy()
            updated_metadata["workspace_id"] = (
                DEFAULT_WORKSPACE_ID
            )

            ids_to_update.append(record_id)
            metadata_to_update.append(updated_metadata)

    if ids_to_update:
        collection.update(
            ids=ids_to_update,
            metadatas=metadata_to_update
        )

        print(
            f"MIGRATION: Assigned {len(ids_to_update)} "
            "existing chunks to the default workspace."
        )


# Run migration when this module is imported.
migrate_legacy_workspace_metadata()


# ==================================================
# 4. STORE DOCUMENT EMBEDDINGS
# ==================================================

def store_embeddings(
    chunks,
    metadatas=None,
    document_id="document",
    workspace_id=DEFAULT_WORKSPACE_ID
):
    if not chunks:
        raise ValueError("No document chunks were provided.")

    document_id = validate_id(
        document_id,
        "document ID"
    )

    workspace_id = validate_id(
        workspace_id,
        "workspace ID"
    )

    if metadatas is None:
        metadatas = [
            {
                "source": document_id,
                "page": 0
            }
            for _ in chunks
        ]

    if len(chunks) != len(metadatas):
        raise ValueError(
            "The number of chunks and metadata entries must match."
        )

    embeddings = generate_embeddings(chunks)

    # Find existing records for this document only.
    existing_records = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    # Delete only records belonging to this workspace.
    ids_to_delete = []

    for record_id, metadata in zip(
        existing_records["ids"],
        existing_records["metadatas"]
    ):
        if not metadata:
            continue

        record_workspace = metadata.get(
            "workspace_id",
            DEFAULT_WORKSPACE_ID
        )

        if record_workspace == workspace_id:
            ids_to_delete.append(record_id)

    if ids_to_delete:
        collection.delete(ids=ids_to_delete)

    updated_metadatas = []

    for metadata in metadatas:
        updated_metadata = metadata.copy()
        updated_metadata["document_id"] = document_id
        updated_metadata["workspace_id"] = workspace_id

        updated_metadatas.append(updated_metadata)

    safe_workspace_id = create_safe_id(workspace_id)
    safe_document_id = create_safe_id(document_id)

    ids = [
        f"{safe_workspace_id}_{safe_document_id}_{i}"
        for i in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=updated_metadatas
    )

    print(
        f"SUCCESS: Stored {len(chunks)} chunks "
        f"for document '{document_id}' "
        f"in workspace '{workspace_id}'!"
    )


# ==================================================
# 5. LIST DOCUMENTS
# ==================================================

def list_documents(workspace_id=None):
    records = collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in records["metadatas"]:
        if not metadata:
            continue

        document_id = metadata.get("document_id")

        if not document_id:
            continue

        record_workspace = metadata.get(
            "workspace_id",
            DEFAULT_WORKSPACE_ID
        )

        if (
            workspace_id is not None
            and record_workspace != workspace_id
        ):
            continue

        document_key = (
            record_workspace,
            document_id
        )

        if document_key not in documents:
            documents[document_key] = {
                "document_id": document_id,
                "workspace_id": record_workspace,
                "source": metadata.get("source", "Unknown"),
                "chunk_count": 0,
                "pages": set()
            }

        documents[document_key]["chunk_count"] += 1

        page = metadata.get("page")

        if page is not None and page > 0:
            documents[document_key]["pages"].add(page)

    result = []

    for document in documents.values():
        document["page_count"] = len(document["pages"])
        del document["pages"]
        result.append(document)

    return sorted(
        result,
        key=lambda item: item["source"].lower()
    )


# ==================================================
# 6. DOCUMENT STATISTICS
# ==================================================

def get_document_stats(
    document_id,
    workspace_id=DEFAULT_WORKSPACE_ID
):
    document_id = validate_id(
        document_id,
        "document ID"
    )

    workspace_id = validate_id(
        workspace_id,
        "workspace ID"
    )

    records = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    pages = set()
    source = "Unknown"
    matching_ids = []

    for record_id, metadata in zip(
        records["ids"],
        records["metadatas"]
    ):
        if not metadata:
            continue

        record_workspace = metadata.get(
            "workspace_id",
            DEFAULT_WORKSPACE_ID
        )

        if record_workspace != workspace_id:
            continue

        matching_ids.append(record_id)

        source = metadata.get("source", source)

        page = metadata.get("page")

        if page is not None and page > 0:
            pages.add(page)

    if not matching_ids:
        return None

    return {
        "document_id": document_id,
        "workspace_id": workspace_id,
        "source": source,
        "chunk_count": len(matching_ids),
        "page_count": len(pages)
    }


# ==================================================
# 7. DELETE DOCUMENT
# ==================================================

def delete_document(
    document_id,
    workspace_id=DEFAULT_WORKSPACE_ID
):
    document_id = validate_id(
        document_id,
        "document ID"
    )

    workspace_id = validate_id(
        workspace_id,
        "workspace ID"
    )

    records = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    ids_to_delete = []

    for record_id, metadata in zip(
        records["ids"],
        records["metadatas"]
    ):
        if not metadata:
            continue

        record_workspace = metadata.get(
            "workspace_id",
            DEFAULT_WORKSPACE_ID
        )

        if record_workspace == workspace_id:
            ids_to_delete.append(record_id)

    if not ids_to_delete:
        return 0

    collection.delete(ids=ids_to_delete)

    print(
        f"SUCCESS: Deleted {len(ids_to_delete)} chunks "
        f"for document '{document_id}' "
        f"from workspace '{workspace_id}'!"
    )

    return len(ids_to_delete)


# ==================================================
# 8. DISCOVER WORKSPACES FROM DOCUMENTS
# ==================================================

def list_workspaces():
    records = collection.get(
        include=["metadatas"]
    )

    workspaces = {}

    for metadata in records["metadatas"]:
        if not metadata:
            continue

        workspace_id = metadata.get(
            "workspace_id",
            DEFAULT_WORKSPACE_ID
        )

        if workspace_id not in workspaces:
            workspaces[workspace_id] = {
                "workspace_id": workspace_id,
                "document_count": set(),
                "chunk_count": 0
            }

        document_id = metadata.get("document_id")

        if document_id:
            workspaces[workspace_id]["document_count"].add(
                document_id
            )

        workspaces[workspace_id]["chunk_count"] += 1

    if DEFAULT_WORKSPACE_ID not in workspaces:
        workspaces[DEFAULT_WORKSPACE_ID] = {
            "workspace_id": DEFAULT_WORKSPACE_ID,
            "document_count": set(),
            "chunk_count": 0
        }

    result = []

    for workspace in workspaces.values():
        workspace["document_count"] = len(
            workspace["document_count"]
        )

        result.append(workspace)

    return sorted(
        result,
        key=lambda item: item["workspace_id"].lower()
    )
