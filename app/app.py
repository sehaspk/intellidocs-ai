import html
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import ollama
import streamlit as st
import streamlit.components.v1 as components

from backend.document_loader import extract_pages
from backend.chat_history import (
    initialize_database,
    create_conversation,
    list_conversations,
    get_conversation,
    update_conversation_scope,
    delete_conversation,
    clear_conversation_messages,
    add_message,
    get_messages,
)
from backend.workspace_manager import (
    initialize_workspaces,
    create_workspace,
    list_workspaces,
    get_workspace,
    rename_workspace,
    delete_workspace,
    DEFAULT_WORKSPACE_ID,
)
from rag.text_splitter import chunk_pages
from rag.vector_store import (
    store_embeddings,
    delete_document,
    list_documents,
)
from rag.answer_generator import generate_answer
from rag.summarizer import summarize_document
from rag.information_extractor import extract_document_information
from rag.document_comparator import compare_documents


# ============================================================
# 1. PAGE CONFIGURATION AND INITIALIZATION
# ============================================================

st.set_page_config(
    page_title="IntelliDocs AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="auto"
)

DATA_DIR = Path("data")
UPLOAD_DIR = DATA_DIR / "uploads"
SUMMARY_DIR = DATA_DIR / "summaries"
LEGACY_SUMMARY_FILE = DATA_DIR / "document_summaries.json"

MAX_UPLOAD_SIZE_MB = 50
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MAX_CHAT_QUESTION_CHARS = 5000

# This exact text is stored in the database as a conversation scope,
# so it must never be reworded.
ALL_DOCUMENTS_SCOPE = "🌐 Search All Documents"

initialize_database()
initialize_workspaces()


# ============================================================
# 2. WORKSPACE AND DOCUMENT HELPERS
# ============================================================

def create_document_id(filename):
    """Generate a stable document ID from its filename."""

    return re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        Path(filename).stem.lower()
    )


def get_summary_file(workspace_id):
    """Return the summary storage file for one workspace."""

    safe_workspace_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        workspace_id
    )

    return SUMMARY_DIR / f"{safe_workspace_id}.json"


def load_saved_summaries(workspace_id):
    """Load summaries belonging to one workspace."""

    summary_file = get_summary_file(workspace_id)

    if summary_file.exists():
        file_to_load = summary_file

    elif (
        workspace_id == DEFAULT_WORKSPACE_ID
        and LEGACY_SUMMARY_FILE.exists()
    ):
        file_to_load = LEGACY_SUMMARY_FILE

    else:
        return {}

    try:
        with open(file_to_load, "r", encoding="utf-8") as file:
            summaries = json.load(file)

        if not isinstance(summaries, dict):
            raise ValueError(
                "Summary storage must contain a JSON object."
            )

        return summaries

    except (json.JSONDecodeError, OSError, ValueError) as error:
        st.warning(f"Could not load saved summaries: {error}")
        return {}


def save_summaries():
    """Save summaries separately for the active workspace."""

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    summary_file = get_summary_file(
        st.session_state.active_workspace_id
    )

    temporary_file = summary_file.with_suffix(".tmp")

    try:
        with open(temporary_file, "w", encoding="utf-8") as file:
            json.dump(
                st.session_state.document_summaries,
                file,
                indent=4,
                ensure_ascii=False
            )

        os.replace(temporary_file, summary_file)

    except OSError:
        try:
            if temporary_file.exists():
                temporary_file.unlink()
        except OSError:
            pass

        raise


def get_stored_documents(workspace_id):
    """Get indexed documents belonging to one workspace."""

    records = list_documents(workspace_id=workspace_id)

    documents = {}

    for record in records:
        filename = record.get("source")

        if not filename:
            continue

        documents[filename] = {
            "pages": record.get("page_count", 0),
            "chunks": record.get("chunk_count", 0),
            "document_id": record.get("document_id"),
            "workspace_id": record.get("workspace_id")
        }

    return documents


# ------------------------------------------------------------
# Read-only helpers used only by the presentation layer
# ------------------------------------------------------------

def get_archived_file_info(workspace_id, filename):
    """Return size and date of the archived original file, if any."""

    try:
        path = UPLOAD_DIR / workspace_id / Path(filename).name

        if path.is_file():
            stat = path.stat()

            return {
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(
                    stat.st_mtime,
                    tz=timezone.utc
                )
            }

    except (OSError, ValueError):
        pass

    return None


def format_file_size(size_bytes):
    """Format a byte count for display."""

    size = float(size_bytes)

    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            if unit == "B":
                return f"{size:.0f} {unit}"
            return f"{size:.1f} {unit}"

        size /= 1024


def parse_timestamp(value):
    """Convert an ISO timestamp or datetime into an aware datetime."""

    if isinstance(value, datetime):
        parsed = value

    else:
        try:
            parsed = datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed


def format_relative_time(value):
    """Return text such as '5 min ago' or 'Dec 13, 2026'."""

    parsed = parse_timestamp(value)

    if parsed is None:
        return ""

    seconds = int(
        (datetime.now(timezone.utc) - parsed).total_seconds()
    )

    if seconds < 60:
        return "just now"

    if seconds < 3600:
        return f"{seconds // 60} min ago"

    if seconds < 86400:
        return f"{seconds // 3600} hr ago"

    if seconds < 7 * 86400:
        days = seconds // 86400
        return f"{days} day{'s' if days != 1 else ''} ago"

    return parsed.astimezone().strftime("%b %d, %Y")


def queue_flash(level, text):
    """Keep a message alive across st.rerun() so the user can read it."""

    st.session_state.flash_messages.append((level, text))


@st.cache_data(ttl=10, show_spinner=False)
def check_ollama_status():
    """Check Ollama at most once every 10 seconds."""

    try:
        ollama.list()
        return True

    except Exception:
        return False


# ============================================================
# 3. CONVERSATION HELPERS
# ============================================================

def ensure_workspace_conversation(workspace_id):
    """Ensure the selected workspace has a conversation."""

    conversations = list_conversations(
        workspace_id=workspace_id
    )

    if not conversations:
        conversation_id = create_conversation(
            workspace_id=workspace_id
        )

        conversations = list_conversations(
            workspace_id=workspace_id
        )

    else:
        conversation_id = conversations[0]["id"]

    return conversations, conversation_id


def switch_conversation():
    """Load a conversation belonging to the active workspace."""

    conversation_id = st.session_state.conversation_selector
    conversation = get_conversation(conversation_id)

    if (
        conversation
        and conversation.get("workspace_id")
        == st.session_state.active_workspace_id
    ):
        st.session_state.active_conversation_id = conversation_id

        st.session_state.chat_history = get_messages(
            conversation_id
        )

        st.session_state.chat_search_scope = (
            conversation["scope_label"]
        )


def start_new_conversation():
    """Create a new conversation in the active workspace."""

    workspace_id = st.session_state.active_workspace_id

    conversation_id = create_conversation(
        workspace_id=workspace_id
    )

    st.session_state.active_conversation_id = conversation_id
    st.session_state.conversation_selector = conversation_id
    st.session_state.chat_history = []
    st.session_state.chat_search_scope = ALL_DOCUMENTS_SCOPE

    st.session_state.pending_chat_retry = None
    st.session_state.pending_chat_error = None


def remove_current_conversation():
    """Delete the current conversation."""

    conversation_id = st.session_state.active_conversation_id
    workspace_id = st.session_state.active_workspace_id

    delete_conversation(conversation_id)

    conversations, next_id = ensure_workspace_conversation(
        workspace_id
    )

    conversation = get_conversation(next_id)

    st.session_state.active_conversation_id = next_id
    st.session_state.conversation_selector = next_id
    st.session_state.chat_history = get_messages(next_id)

    st.session_state.chat_search_scope = (
        conversation["scope_label"]
        if conversation
        else ALL_DOCUMENTS_SCOPE
    )

    st.session_state.pending_chat_retry = None
    st.session_state.pending_chat_error = None


def clear_current_conversation():
    """Clear messages while retaining the conversation."""

    conversation_id = st.session_state.active_conversation_id

    clear_conversation_messages(conversation_id)

    st.session_state.chat_history = []
    st.session_state.pending_chat_retry = None
    st.session_state.pending_chat_error = None


def retry_pending_chat_answer():
    """Retry a failed answer without saving the user question again."""

    pending = st.session_state.get("pending_chat_retry")

    if not isinstance(pending, dict):
        raise ValueError("There is no failed question to retry.")

    required_fields = [
        "question",
        "conversation_id",
        "document_id",
        "workspace_id"
    ]

    if not all(field in pending for field in required_fields):
        raise ValueError(
            "The saved retry information is incomplete. "
            "Please submit your question again."
        )

    question = pending["question"]

    if not isinstance(question, str) or not question.strip():
        raise ValueError("The saved question is invalid.")

    if len(question) > MAX_CHAT_QUESTION_CHARS:
        raise ValueError(
            "The saved question exceeds the maximum allowed length."
        )

    conversation_id = pending["conversation_id"]

    if not isinstance(conversation_id, str) or not conversation_id:
        raise ValueError("The saved conversation ID is invalid.")

    workspace_id = pending["workspace_id"]

    if not isinstance(workspace_id, str) or not workspace_id:
        raise ValueError("The saved workspace ID is invalid.")

    saved_messages = get_messages(conversation_id)

    if not saved_messages:
        raise ValueError("The original question was not found.")

    last_message = saved_messages[-1]

    if (
        last_message.get("role") != "user"
        or last_message.get("content") != question
    ):
        raise ValueError(
            "Chat history has changed. Please submit your question again."
        )

    previous_messages = saved_messages[:-1]

    result = generate_answer(
        question,
        document_id=pending["document_id"],
        chat_history=previous_messages,
        workspace_id=workspace_id
    )

    if not isinstance(result, dict):
        raise ValueError(
            "The answer generator returned an invalid result."
        )

    answer = result.get(
        "answer",
        "No answer was generated."
    )

    sources = result.get("sources", [])

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(
            "The answer generator returned an empty answer."
        )

    if not isinstance(sources, list):
        sources = []

    add_message(
        conversation_id,
        "assistant",
        answer,
        sources
    )

    if (
        st.session_state.active_conversation_id
        == conversation_id
    ):
        st.session_state.chat_history = get_messages(
            conversation_id
        )

    st.session_state.pending_chat_retry = None
    st.session_state.pending_chat_error = None


# ============================================================
# 4. WORKSPACE CALLBACKS
# ============================================================

def switch_workspace():
    """Switch workspace and restore its saved state."""

    workspace_id = st.session_state.workspace_selector

    st.session_state.active_workspace_id = workspace_id

    st.session_state.document_summaries = load_saved_summaries(
        workspace_id
    )

    st.session_state.processed_documents = get_stored_documents(
        workspace_id
    )

    conversations, conversation_id = ensure_workspace_conversation(
        workspace_id
    )

    conversation = get_conversation(conversation_id)

    st.session_state.active_conversation_id = conversation_id
    st.session_state.conversation_selector = conversation_id

    st.session_state.chat_history = get_messages(
        conversation_id
    )

    st.session_state.chat_search_scope = (
        conversation["scope_label"]
        if conversation
        else ALL_DOCUMENTS_SCOPE
    )

    st.session_state.comparison_result = None
    st.session_state.comparison_pair = None

    st.session_state.pending_delete_document_id = None
    st.session_state.pending_delete_filename = None

    st.session_state.pending_chat_retry = None
    st.session_state.pending_chat_error = None


def create_workspace_callback():
    """Create a workspace and switch to it safely."""

    try:
        workspace_name = st.session_state.new_workspace_name.strip()

        if not workspace_name:
            raise ValueError("Enter a workspace name.")

        new_id = create_workspace(workspace_name)

        st.session_state.active_workspace_id = new_id
        st.session_state.workspace_selector = new_id

        st.session_state.document_summaries = {}
        st.session_state.processed_documents = {}

        conversations, conversation_id = ensure_workspace_conversation(
            new_id
        )

        conversation = get_conversation(conversation_id)

        st.session_state.active_conversation_id = conversation_id
        st.session_state.conversation_selector = conversation_id
        st.session_state.chat_history = get_messages(conversation_id)

        st.session_state.chat_search_scope = (
            conversation["scope_label"]
            if conversation
            else ALL_DOCUMENTS_SCOPE
        )

        st.session_state.comparison_result = None
        st.session_state.comparison_pair = None

        st.session_state.pending_delete_document_id = None
        st.session_state.pending_delete_filename = None

        st.session_state.pending_chat_retry = None
        st.session_state.pending_chat_error = None

        st.session_state.workspace_action_message = (
            f"Workspace '{workspace_name}' created successfully."
        )

        st.session_state.workspace_action_error = None

        # Empty the name box so it is ready for the next workspace.
        st.session_state.new_workspace_name = ""

    except Exception as error:
        st.session_state.workspace_action_message = None
        st.session_state.workspace_action_error = str(error)


def delete_active_workspace_callback():
    """Delete an empty workspace, including its empty conversations."""

    try:
        workspace_id = st.session_state.active_workspace_id

        if workspace_id == DEFAULT_WORKSPACE_ID:
            raise ValueError(
                "The Default Workspace cannot be deleted."
            )

        workspace_documents = list_documents(
            workspace_id=workspace_id
        )

        if workspace_documents:
            raise ValueError(
                "This workspace still contains documents. "
                "Delete its documents first."
            )

        workspace_conversations = list_conversations(
            workspace_id=workspace_id
        )

        for conversation in workspace_conversations:
            messages = get_messages(conversation["id"])

            if messages:
                raise ValueError(
                    "This workspace contains chat history. "
                    "Delete or clear its conversations first."
                )

        for conversation in workspace_conversations:
            delete_conversation(conversation["id"])

        delete_workspace(workspace_id)

        default_id = DEFAULT_WORKSPACE_ID

        st.session_state.active_workspace_id = default_id
        st.session_state.workspace_selector = default_id

        st.session_state.document_summaries = load_saved_summaries(
            default_id
        )

        st.session_state.processed_documents = get_stored_documents(
            default_id
        )

        conversations, conversation_id = ensure_workspace_conversation(
            default_id
        )

        conversation = get_conversation(conversation_id)

        st.session_state.active_conversation_id = conversation_id
        st.session_state.conversation_selector = conversation_id
        st.session_state.chat_history = get_messages(conversation_id)

        st.session_state.chat_search_scope = (
            conversation["scope_label"]
            if conversation
            else ALL_DOCUMENTS_SCOPE
        )

        st.session_state.comparison_result = None
        st.session_state.comparison_pair = None

        st.session_state.pending_delete_document_id = None
        st.session_state.pending_delete_filename = None

        st.session_state.pending_chat_retry = None
        st.session_state.pending_chat_error = None

        st.session_state.workspace_action_message = (
            "Workspace deleted successfully."
        )

        st.session_state.workspace_action_error = None

    except Exception as error:
        st.session_state.workspace_action_message = None
        st.session_state.workspace_action_error = str(error)


# ============================================================
# 5. INITIAL SESSION STATE
# ============================================================

workspaces = list_workspaces()

workspace_ids = {
    workspace["id"] for workspace in workspaces
}

if "active_workspace_id" not in st.session_state:
    st.session_state.active_workspace_id = DEFAULT_WORKSPACE_ID

if st.session_state.active_workspace_id not in workspace_ids:
    st.session_state.active_workspace_id = DEFAULT_WORKSPACE_ID

active_workspace_id = st.session_state.active_workspace_id

if "workspace_selector" not in st.session_state:
    st.session_state.workspace_selector = active_workspace_id

if "document_summaries" not in st.session_state:
    st.session_state.document_summaries = load_saved_summaries(
        active_workspace_id
    )

if "document_extraction_results" not in st.session_state:
    st.session_state.document_extraction_results = {}

if "pending_delete_document_id" not in st.session_state:
    st.session_state.pending_delete_document_id = None

if "pending_delete_filename" not in st.session_state:
    st.session_state.pending_delete_filename = None

if "comparison_result" not in st.session_state:
    st.session_state.comparison_result = None

if "comparison_pair" not in st.session_state:
    st.session_state.comparison_pair = None

if "processed_documents" not in st.session_state:
    st.session_state.processed_documents = get_stored_documents(
        active_workspace_id
    )

if "workspace_action_message" not in st.session_state:
    st.session_state.workspace_action_message = None

if "workspace_action_error" not in st.session_state:
    st.session_state.workspace_action_error = None

if "pending_chat_retry" not in st.session_state:
    st.session_state.pending_chat_retry = None

if "pending_chat_error" not in st.session_state:
    st.session_state.pending_chat_error = None

# New keys added by the redesign (presentation only)
if "flash_messages" not in st.session_state:
    st.session_state.flash_messages = []

if "upload_nonce" not in st.session_state:
    st.session_state.upload_nonce = 0

if "scope_widget_conversation" not in st.session_state:
    st.session_state.scope_widget_conversation = None

saved_conversations, initial_conversation_id = (
    ensure_workspace_conversation(active_workspace_id)
)

valid_conversation_ids = {
    conversation["id"]
    for conversation in saved_conversations
}

if (
    st.session_state.get("active_conversation_id")
    not in valid_conversation_ids
):
    st.session_state.active_conversation_id = initial_conversation_id

if (
    st.session_state.get("conversation_selector")
    not in valid_conversation_ids
):
    st.session_state.conversation_selector = (
        st.session_state.active_conversation_id
    )

if "chat_history" not in st.session_state:
    st.session_state.chat_history = get_messages(
        st.session_state.active_conversation_id
    )

active_conversation = get_conversation(
    st.session_state.active_conversation_id
)

if "chat_search_scope" not in st.session_state:
    st.session_state.chat_search_scope = (
        active_conversation["scope_label"]
        if active_conversation
        else ALL_DOCUMENTS_SCOPE
    )


# ============================================================
# 6. DESIGN SYSTEM
# ============================================================
# Everything visual lives in this section and the helpers in
# section 7. Colors, spacing and component styles are defined once
# here as CSS variables and reused everywhere.

DESIGN_SYSTEM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

/* ---------- Design tokens ---------- */

:root {
    --bg: #070A14;
    --bg-2: #0D1425;
    --surface: #111A2E;
    --elevated: #18233B;
    --violet: #8B5CF6;
    --blue: #4F8CFF;
    --cyan: #38BDF8;
    --text: #F8FAFC;
    --muted: #A5B1CA;
    --faint: #8794B0;
    --border: rgba(148, 163, 184, 0.15);
    --border-strong: rgba(148, 163, 184, 0.30);
    --ok: #34D399;
    --warn: #FBBF24;
    --danger: #F87171;
    --radius: 16px;
    --font: "Inter", "Segoe UI", system-ui, -apple-system, Roboto, "Helvetica Neue", Arial, sans-serif;
    --display: "Space Grotesk", "Inter", "Segoe UI", system-ui, sans-serif;
    --mono: "Cascadia Code", "SFMono-Regular", Consolas, Menlo, monospace;
}

@keyframes id-aurora {
    0%   { transform: translate3d(0, 0, 0) scale(1); }
    100% { transform: translate3d(-2%, 3%, 0) scale(1.08); }
}
@keyframes id-rise {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: none; }
}
@keyframes id-float {
    0%, 100% { transform: translateY(0); }
    50%      { transform: translateY(-7px); }
}
@keyframes id-dash { to { stroke-dashoffset: -18; } }
@keyframes id-pulse {
    0%   { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.55); }
    100% { box-shadow: 0 0 0 9px rgba(52, 211, 153, 0); }
}

/* ---------- App shell ---------- */

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: var(--font);
}

.stApp::before {
    content: "";
    position: fixed;
    inset: -10%;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(620px 420px at 14% 10%, rgba(139, 92, 246, 0.22), transparent 70%),
        radial-gradient(560px 420px at 88% 6%, rgba(56, 189, 248, 0.13), transparent 70%),
        radial-gradient(720px 520px at 62% 100%, rgba(79, 140, 255, 0.12), transparent 70%);
    animation: id-aurora 24s ease-in-out infinite alternate;
}

.stApp::after {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    background-image: radial-gradient(rgba(148, 163, 184, 0.11) 1px, transparent 1px);
    background-size: 26px 26px;
    -webkit-mask-image: radial-gradient(ellipse at 50% 0%, #000 0%, transparent 72%);
    mask-image: radial-gradient(ellipse at 50% 0%, #000 0%, transparent 72%);
}

[data-testid="stAppViewContainer"],
[data-testid="stSidebar"] { position: relative; z-index: 1; }

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
.stDeployButton { display: none !important; }

.block-container {
    max-width: 1280px;
    padding-top: 4.2rem;
    padding-bottom: 3rem;
}

footer { visibility: hidden; }

h1, h2, h3, h4 {
    color: var(--text) !important;
    font-family: var(--display);
    letter-spacing: -0.025em;
}

[data-testid="stCaptionContainer"] { color: var(--muted); }

/* ---------- Sidebar ---------- */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090D1A 0%, #0D1425 100%);
    border-right: 1px solid var(--border);
}

.id-brand { display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.3rem; }

.id-brand-mark {
    width: 38px; height: 38px;
    border-radius: 12px;
    background: linear-gradient(135deg, var(--violet), var(--blue) 60%, var(--cyan));
    display: flex; align-items: center; justify-content: center;
    color: #fff;
    box-shadow: 0 8px 24px rgba(99, 102, 241, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.35);
}

.id-brand-name {
    color: var(--text);
    font-family: var(--display);
    font-weight: 700;
    font-size: 1.2rem;
    letter-spacing: -0.03em;
    line-height: 1.05;
}

.id-brand-mark svg { width: 21px; height: 21px; }

.id-brand-tag { color: var(--faint); font-size: 0.66rem; letter-spacing: 0.14em; margin-top: 0.15rem; }

.id-side-label {
    color: var(--faint);
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 1.25rem 0 0.5rem 0;
}

.id-ws-card {
    display: flex; align-items: center; gap: 0.8rem;
    padding: 0.8rem 0.9rem;
    margin-top: 1.1rem;
    border: 1px solid rgba(167, 139, 250, 0.3);
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.16), rgba(79, 140, 255, 0.08));
}

.id-ws-avatar {
    flex: 0 0 auto;
    width: 40px; height: 40px;
    border-radius: 12px;
    background: linear-gradient(135deg, #7C4DDB, #38BDF8);
    color: #fff;
    font-family: var(--display);
    font-weight: 700; font-size: 1.1rem;
    display: flex; align-items: center; justify-content: center;
}

.id-ws-label { color: var(--faint); font-size: 0.64rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
.id-ws-name { color: var(--text); font-weight: 650; font-size: 0.98rem; line-height: 1.25; word-break: break-word; }
.id-ws-meta { color: var(--muted); font-size: 0.76rem; margin-top: 0.1rem; }

.id-status {
    display: flex; align-items: center; gap: 0.6rem;
    padding: 0.65rem 0.8rem;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: rgba(17, 26, 46, 0.7);
    color: var(--text);
    font-size: 0.86rem; font-weight: 550;
}

.id-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--ok); animation: id-pulse 1.8s ease-out infinite; }
.id-dot.off { background: var(--warn); animation: none; }
.id-status small { margin-left: auto; color: var(--faint); font-size: 0.74rem; font-weight: 500; }

.id-side-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.38rem 0;
    color: var(--muted);
    font-size: 0.85rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
}
.id-side-row strong { color: var(--text); font-weight: 650; }

section[data-testid="stSidebar"] [data-testid="stExpander"] details {
    border: 1px solid transparent;
    background: transparent;
    border-radius: 12px;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] details[open] { border-color: var(--border); background: rgba(17, 26, 46, 0.6); }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary { border-radius: 12px; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover { background: rgba(139, 92, 246, 0.12); }

/* ---------- Page header ---------- */

.id-crumb {
    display: flex; align-items: center; gap: 0.55rem;
    margin-bottom: 1rem;
    color: var(--faint);
    font-size: 0.86rem;
}
.id-crumb strong { color: var(--text); font-weight: 650; }
.id-crumb .id-sep { opacity: 0.5; }

.id-section { margin: 0.6rem 0 1rem 0; }

.id-section-title {
    color: var(--text);
    font-family: var(--display);
    font-size: 1.4rem;
    font-weight: 650;
    letter-spacing: -0.03em;
}
.id-section-sub { color: var(--muted); font-size: 0.93rem; margin-top: 0.2rem; }

/* ---------- Hero ---------- */

.id-hero {
    position: relative;
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 1.5rem;
    align-items: center;
    overflow: hidden;
    padding: 2.8rem 2.8rem;
    margin-bottom: 1.2rem;
    border-radius: 26px;
    border: 1px solid rgba(167, 139, 250, 0.30);
    background:
        radial-gradient(900px 420px at 100% 0%, rgba(79, 140, 255, 0.22), transparent 60%),
        radial-gradient(700px 420px at 0% 100%, rgba(139, 92, 246, 0.30), transparent 60%),
        linear-gradient(135deg, rgba(23, 30, 56, 0.94), rgba(11, 17, 32, 0.97));
    box-shadow: 0 30px 80px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.07);
    animation: id-rise 0.55s ease-out both;
}

.id-hero::before {
    content: "";
    position: absolute; inset: 0;
    pointer-events: none;
    background-image:
        linear-gradient(rgba(148, 163, 184, 0.07) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.07) 1px, transparent 1px);
    background-size: 44px 44px;
    -webkit-mask-image: linear-gradient(120deg, #000, transparent 72%);
    mask-image: linear-gradient(120deg, #000, transparent 72%);
}

.id-hero > * { position: relative; }

.id-eyebrow {
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.3rem 0.8rem;
    margin-bottom: 1.1rem;
    border: 1px solid rgba(196, 181, 253, 0.32);
    border-radius: 999px;
    background: rgba(139, 92, 246, 0.14);
    color: #DDD0FF;
    font-size: 0.7rem; font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}
.id-eyebrow::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 10px var(--cyan); }

.id-hero h1 {
    margin: 0 0 1rem 0 !important;
    padding: 0 !important;
    font-family: var(--display);
    font-size: clamp(2rem, 3.3vw, 3rem);
    font-weight: 700;
    line-height: 1.04;
    letter-spacing: -0.045em;
    color: #fff !important;
}

.id-grad {
    background: linear-gradient(95deg, #C4B5FD 0%, #7DB4FF 48%, #67E8F9 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    color: transparent;
}

.id-hero p {
    max-width: 52ch;
    margin: 0 0 1.4rem 0;
    color: #C3CDE3;
    font-size: 1.05rem;
    line-height: 1.7;
}

.id-trust { display: flex; flex-wrap: wrap; gap: 0.5rem 1.2rem; }

.id-trust-item {
    display: inline-flex; align-items: center; gap: 0.45rem;
    color: #D5DDF0;
    font-size: 0.84rem; font-weight: 550;
}
.id-trust-item i {
    width: 18px; height: 18px; border-radius: 50%;
    background: rgba(52, 211, 153, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.5);
    display: inline-block; position: relative;
}
.id-trust-item i::after {
    content: ""; position: absolute; left: 5px; top: 2px;
    width: 4px; height: 8px;
    border: solid var(--ok); border-width: 0 2px 2px 0;
    transform: rotate(45deg);
}

.id-art { width: 100%; height: auto; max-height: 340px; overflow: visible; }
.id-float-a { animation: id-float 7s ease-in-out infinite; }
.id-float-b { animation: id-float 8s ease-in-out -2.5s infinite; }
.id-flow { animation: id-dash 1.6s linear infinite; }

.id-chip {
    display: inline-flex; align-items: center;
    padding: 0.3rem 0.75rem;
    border: 1px solid var(--border-strong);
    border-radius: 999px;
    background: rgba(8, 11, 22, 0.45);
    color: var(--text);
    font-size: 0.8rem; font-weight: 550;
}

/* ---------- Stat cards ---------- */

.id-stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 0.9rem;
    margin-bottom: 1.4rem;
}

.id-stat {
    position: relative;
    padding: 1.1rem 1.2rem;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: linear-gradient(150deg, var(--elevated), var(--surface));
    overflow: hidden;
    transition: border-color 0.2s ease, transform 0.2s ease, box-shadow 0.2s ease;
    animation: id-rise 0.5s ease-out both;
}
.id-stat:nth-child(2) { animation-delay: 0.05s; }
.id-stat:nth-child(3) { animation-delay: 0.10s; }
.id-stat:nth-child(4) { animation-delay: 0.15s; }
.id-stat:nth-child(5) { animation-delay: 0.20s; }

.id-stat::after {
    content: "";
    position: absolute; right: -30px; top: -30px;
    width: 110px; height: 110px; border-radius: 50%;
    background: radial-gradient(circle, rgba(139, 92, 246, 0.22), transparent 70%);
    pointer-events: none;
}

.id-stat:hover {
    border-color: rgba(139, 92, 246, 0.55);
    transform: translateY(-3px);
    box-shadow: 0 14px 34px rgba(76, 60, 180, 0.25);
}

.id-stat-icon {
    width: 34px; height: 34px;
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    margin-bottom: 0.8rem;
    color: #D8CBFF;
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.30), rgba(79, 140, 255, 0.18));
    border: 1px solid rgba(167, 139, 250, 0.35);
}
.id-stat-icon svg { width: 18px; height: 18px; }

.id-stat-label { color: var(--muted); font-size: 0.78rem; font-weight: 600; letter-spacing: 0.03em; }

.id-stat-value {
    color: var(--text);
    font-family: var(--display);
    font-size: 2.1rem; font-weight: 700;
    letter-spacing: -0.04em;
    margin-top: 0.15rem; line-height: 1.1;
    font-variant-numeric: tabular-nums;
}

.id-stat-hint { color: var(--faint); font-size: 0.76rem; margin-top: 0.25rem; }

/* ---------- Health rings ---------- */

.id-health {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.8rem;
    margin-bottom: 1rem;
}

.id-ring-card {
    display: flex; align-items: center; gap: 0.9rem;
    padding: 0.95rem 1rem;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: linear-gradient(150deg, var(--elevated), var(--surface));
}

.id-ring { width: 72px; height: 72px; flex: 0 0 auto; }
.id-ring-bg { fill: none; stroke: rgba(148, 163, 184, 0.18); stroke-width: 7; }
.id-ring-fg { fill: none; stroke-width: 7; stroke-linecap: round; transition: stroke-dasharray 0.6s ease; }
.id-ring-num { fill: var(--text); font-family: var(--display); font-size: 15px; font-weight: 700; text-anchor: middle; dominant-baseline: central; }

.id-ring-title { color: var(--text); font-weight: 650; font-size: 0.9rem; }
.id-ring-text { color: var(--faint); font-size: 0.78rem; margin-top: 0.15rem; line-height: 1.4; }

/* ---------- Workflow steps ---------- */

.id-steps {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.8rem;
    margin-bottom: 1.4rem;
}

.id-step {
    display: flex; gap: 0.8rem;
    padding: 0.95rem 1.05rem;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: rgba(17, 26, 46, 0.75);
}

.id-step-num {
    flex: 0 0 auto;
    width: 30px; height: 30px; border-radius: 50%;
    border: 1px solid var(--border-strong);
    display: flex; align-items: center; justify-content: center;
    color: var(--muted); font-size: 0.82rem; font-weight: 700;
}

.id-step.current { border-color: rgba(139, 92, 246, 0.55); background: linear-gradient(135deg, rgba(139, 92, 246, 0.14), rgba(17, 26, 46, 0.75)); }
.id-step.current .id-step-num { border-color: var(--violet); color: #fff; background: linear-gradient(135deg, #7C4DDB, #4F7BEA); }
.id-step.done { border-color: rgba(52, 211, 153, 0.35); }
.id-step.done .id-step-num { background: rgba(52, 211, 153, 0.16); border-color: rgba(52, 211, 153, 0.5); color: var(--ok); }

.id-step-title { color: var(--text); font-weight: 650; font-size: 0.95rem; }
.id-step-text { color: var(--muted); font-size: 0.83rem; margin-top: 0.1rem; line-height: 1.45; }

/* ---------- Badges ---------- */

.id-badge {
    display: inline-block;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    color: var(--muted);
    font-size: 0.72rem; font-weight: 650;
    letter-spacing: 0.02em;
    white-space: nowrap;
}
.id-badge-ok { color: var(--ok); border-color: rgba(52, 211, 153, 0.4); background: rgba(52, 211, 153, 0.08); }
.id-badge-info { color: #9CC0FF; border-color: rgba(79, 140, 255, 0.4); background: rgba(79, 140, 255, 0.09); }
.id-badge-violet { color: #CDBBFF; border-color: rgba(139, 92, 246, 0.45); background: rgba(139, 92, 246, 0.10); }
.id-badge-warn { color: var(--warn); border-color: rgba(251, 191, 36, 0.4); background: rgba(251, 191, 36, 0.08); }

/* ---------- Document rows ---------- */

.id-doc {
    display: flex; align-items: center; gap: 0.95rem;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.6rem;
    border: 1px solid var(--border);
    border-radius: 14px;
    background: rgba(17, 26, 46, 0.85);
    transition: border-color 0.18s ease, background 0.18s ease, transform 0.18s ease;
}
.id-doc:hover { border-color: rgba(139, 92, 246, 0.5); background: var(--elevated); transform: translateX(3px); }

.id-doc-type {
    flex: 0 0 auto;
    width: 42px; height: 46px;
    border-radius: 10px;
    background: linear-gradient(160deg, rgba(79, 140, 255, 0.22), rgba(79, 140, 255, 0.08));
    border: 1px solid rgba(79, 140, 255, 0.4);
    color: #A9C8FF;
    display: flex; align-items: flex-end; justify-content: center;
    padding-bottom: 6px;
    font-size: 0.64rem; font-weight: 800; letter-spacing: 0.06em;
}
.id-doc-type.t-pdf {
    background: linear-gradient(160deg, rgba(251, 113, 133, 0.24), rgba(251, 113, 133, 0.08));
    border-color: rgba(251, 113, 133, 0.45);
    color: #FDA4AF;
}

.id-doc-main { flex: 1 1 auto; min-width: 0; }
.id-doc-name { color: var(--text); font-weight: 650; font-size: 0.96rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.id-doc-meta { color: var(--faint); font-size: 0.8rem; margin-top: 0.12rem; }
.id-doc-badges { display: flex; flex-wrap: wrap; gap: 0.35rem; justify-content: flex-end; }
.id-mono { font-family: var(--mono); font-size: 0.78rem; color: var(--faint); }

/* ---------- Conversation rows ---------- */

.id-convo {
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: rgba(17, 26, 46, 0.85);
}
.id-convo.active { border-color: rgba(139, 92, 246, 0.55); background: linear-gradient(135deg, rgba(139, 92, 246, 0.12), rgba(17, 26, 46, 0.85)); }
.id-convo-title { color: var(--text); font-weight: 600; font-size: 0.92rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.id-convo-meta { color: var(--faint); font-size: 0.78rem; margin-top: 0.1rem; }

/* ---------- Empty states ---------- */

.id-empty {
    padding: 2rem 1.4rem;
    border: 1px dashed var(--border-strong);
    border-radius: var(--radius);
    background: radial-gradient(400px 200px at 50% 0%, rgba(139, 92, 246, 0.10), transparent 70%), rgba(17, 26, 46, 0.5);
    text-align: center;
}
.id-empty-icon {
    width: 50px; height: 50px;
    margin: 0 auto 0.8rem auto;
    border-radius: 15px;
    display: flex; align-items: center; justify-content: center;
    color: #D8CBFF;
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.30), rgba(79, 140, 255, 0.18));
    border: 1px solid rgba(167, 139, 250, 0.35);
}
.id-empty-icon svg { width: 24px; height: 24px; }
.id-empty-title { color: var(--text); font-family: var(--display); font-weight: 650; font-size: 1.05rem; }
.id-empty-text { color: var(--muted); font-size: 0.88rem; margin: 0.35rem auto 0 auto; max-width: 46ch; line-height: 1.55; }

/* ---------- Capability cards ---------- */

.id-cap-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 0.9rem;
    margin-top: 0.4rem;
}

.id-cap {
    padding: 1.1rem 1.2rem;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: linear-gradient(150deg, var(--elevated), var(--surface));
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.id-cap:hover { border-color: rgba(56, 189, 248, 0.5); transform: translateY(-3px); }
.id-cap .id-stat-icon { margin-bottom: 0.7rem; }
.id-cap-title { color: var(--text); font-weight: 650; font-size: 0.97rem; }
.id-cap-text { color: var(--muted); font-size: 0.85rem; margin-top: 0.3rem; line-height: 1.55; }

/* ---------- Source references ---------- */

.id-source {
    display: flex; align-items: center; gap: 0.7rem;
    padding: 0.6rem 0.8rem;
    margin-bottom: 0.45rem;
    border: 1px solid var(--border);
    border-left: 3px solid var(--cyan);
    border-radius: 10px;
    background: rgba(56, 189, 248, 0.05);
}
.id-source-name { color: var(--text); font-weight: 600; font-size: 0.88rem; flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* ---------- Reports ---------- */

.id-report-label {
    margin: 1.4rem 0 0.55rem 0;
    color: var(--faint);
    font-size: 0.72rem; font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.id-callout {
    padding: 1.1rem 1.3rem;
    border: 1px solid var(--border);
    border-left: 3px solid var(--violet);
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.10), rgba(17, 26, 46, 0.6));
    color: var(--text);
    line-height: 1.75;
    white-space: pre-wrap;
}
.id-callout.blue { border-left-color: var(--blue); background: linear-gradient(135deg, rgba(79, 140, 255, 0.10), rgba(17, 26, 46, 0.6)); }

.id-point {
    display: flex; gap: 0.9rem;
    padding: 0.8rem 1rem;
    margin-bottom: 0.5rem;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: rgba(17, 26, 46, 0.85);
    color: var(--text);
    line-height: 1.6;
}
.id-point-num { flex: 0 0 auto; color: var(--violet); font-family: var(--display); font-weight: 700; font-size: 0.95rem; padding-top: 0.05rem; }

.id-topic-row { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.id-topic {
    padding: 0.35rem 0.85rem;
    border: 1px solid rgba(79, 140, 255, 0.38);
    border-radius: 999px;
    background: rgba(79, 140, 255, 0.10);
    color: #C9DBFF;
    font-size: 0.86rem;
}

.id-evidence {
    margin: 0.45rem 0;
    padding: 0.75rem 1rem;
    border-left: 3px solid var(--cyan);
    border-radius: 0 12px 12px 0;
    background: rgba(56, 189, 248, 0.06);
    color: var(--text);
    font-size: 0.9rem; line-height: 1.65;
    white-space: pre-wrap;
}

.id-kv { display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; margin-bottom: 0.45rem; }
.id-kv-key { color: var(--faint); font-size: 0.74rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; margin-right: 0.2rem; }

.id-compare-docs { display: grid; grid-template-columns: 1fr 1fr; gap: 0.9rem; margin: 0.2rem 0 0.9rem 0; }
.id-compare-label { color: var(--faint); font-size: 0.7rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.3rem; }

.id-gauge { height: 8px; border-radius: 999px; background: rgba(148, 163, 184, 0.18); overflow: hidden; margin-top: 0.7rem; }
.id-gauge-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--violet), var(--cyan)); }


/* ---------- Workspace bar and pipeline ---------- */

.id-ws-main { margin-top: 0; margin-bottom: 0.9rem; padding: 0.95rem 1.15rem; }
.id-ws-main .id-ws-avatar { width: 46px; height: 46px; font-size: 1.25rem; border-radius: 14px; }
.id-ws-main .id-ws-name { font-family: var(--display); font-size: 1.2rem; }

.id-pipe { position: relative; margin-top: 0.6rem; }
.id-pipe::before {
    content: ""; position: absolute; left: 15px; top: 18px; bottom: 18px; width: 2px;
    background: linear-gradient(180deg, var(--violet), var(--cyan));
    opacity: 0.45;
}
.id-pipe-step { position: relative; display: flex; gap: 0.9rem; padding: 0.55rem 0; }
.id-pipe-dot {
    flex: 0 0 auto; z-index: 1;
    width: 32px; height: 32px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #7C4DDB, #4F7BEA);
    color: #fff; font-weight: 700; font-size: 0.85rem;
    box-shadow: 0 6px 16px rgba(99, 102, 241, 0.4);
}
.id-pipe-title { color: var(--text); font-weight: 650; font-size: 0.95rem; }
.id-pipe-text { color: var(--muted); font-size: 0.84rem; margin-top: 0.1rem; line-height: 1.5; }

/* Animated light running around the hero border */
@property --id-angle { syntax: "<angle>"; initial-value: 0deg; inherits: false; }
@keyframes id-spin { to { --id-angle: 360deg; } }

.id-hero::after {
    content: "";
    position: absolute; inset: 0;
    border-radius: inherit;
    padding: 1.5px;
    background: conic-gradient(from var(--id-angle), transparent 0 68%, rgba(139, 92, 246, 0.95) 82%, rgba(56, 189, 248, 0.95) 92%, transparent 100%);
    -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
    -webkit-mask-composite: xor;
    mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
    mask-composite: exclude;
    animation: id-spin 8s linear infinite;
    pointer-events: none;
}

.id-art { max-height: 380px; filter: drop-shadow(0 20px 40px rgba(99, 102, 241, 0.25)); }

/* Soft sheen that sweeps over primary buttons on hover */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background-size: 160% 100%;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background-position: 100% 0;
}

/* ---------- Footer ---------- */

.id-footer {
    margin-top: 2.5rem;
    padding-top: 1.3rem;
    border-top: 1px solid var(--border);
    text-align: center;
    color: var(--faint);
    font-size: 0.8rem; line-height: 1.7;
}
.id-footer strong { color: var(--muted); font-family: var(--display); }

/* ---------- Streamlit components ---------- */

.stTabs [role="tablist"] {
    gap: 0.3rem;
    padding: 0.35rem;
    margin-bottom: 1.2rem;
    border: 1px solid var(--border);
    border-radius: 16px;
    background: rgba(13, 20, 37, 0.82);
    -webkit-backdrop-filter: blur(14px);
    backdrop-filter: blur(14px);
    width: fit-content;
    max-width: 100%;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
}

.stTabs [role="tab"] {
    height: 2.55rem;
    padding: 0 1.2rem;
    color: var(--muted);
    font-weight: 600;
    border-radius: 11px;
    transition: color 0.15s ease, background 0.15s ease;
}
.stTabs [role="tab"]:hover { color: var(--text); background: rgba(139, 92, 246, 0.12); }

.stTabs [role="tab"][aria-selected="true"] {
    color: #fff;
    background: linear-gradient(110deg, #7C4DDB, #4F7BEA);
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.38);
}

.stTabs [role="tab"] [class*="SelectionIndicator"],
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"],
.stTabs [data-testid="stTabsHighlight"] { display: none; }

.stButton > button,
.stDownloadButton > button {
    min-height: 2.7rem;
    border: 1px solid var(--border-strong);
    border-radius: 12px;
    background: var(--elevated);
    color: var(--text);
    font-weight: 600;
    transition: border-color 0.15s ease, background 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: var(--violet);
    background: #1F2D4A;
    color: #fff;
    transform: translateY(-1px);
}
.stButton > button:active { transform: translateY(0); }

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    border-color: rgba(167, 139, 250, 0.6);
    background: linear-gradient(110deg, #7C4DDB, #4F7BEA);
    color: #fff;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.28);
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(110deg, #8B5CF6, #5B8DF5);
    box-shadow: 0 10px 28px rgba(99, 102, 241, 0.45);
}

.st-key-delete_conversation button,
.st-key-delete_workspace_button button,
.st-key-prepare_document_deletion button,
.st-key-confirm_document_deletion button,
.st-key-clear_chat button {
    border-color: rgba(248, 113, 113, 0.5);
    background: rgba(248, 113, 113, 0.08);
    color: #FCA5A5;
    box-shadow: none;
}
.st-key-delete_conversation button:hover,
.st-key-delete_workspace_button button:hover,
.st-key-prepare_document_deletion button:hover,
.st-key-confirm_document_deletion button:hover,
.st-key-clear_chat button:hover {
    border-color: var(--danger);
    background: rgba(248, 113, 113, 0.16);
    color: #FECACA;
}

button:focus-visible, input:focus-visible, textarea:focus-visible {
    outline: 2px solid var(--cyan) !important;
    outline-offset: 2px;
}

[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stVerticalBlock"] {
    border-color: rgba(148, 163, 184, 0.20);
    border-radius: var(--radius);
}

[data-testid="stExpander"] details {
    border: 1px solid var(--border);
    border-radius: 12px;
    background: rgba(17, 26, 46, 0.6);
}

[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploader"] section {
    padding: 1.6rem 1.2rem;
    border: 1.5px dashed rgba(139, 92, 246, 0.6);
    border-radius: var(--radius);
    background: radial-gradient(420px 160px at 50% 0%, rgba(139, 92, 246, 0.14), transparent 70%), rgba(79, 70, 160, 0.06);
    transition: border-color 0.18s ease, background 0.18s ease;
}
[data-testid="stFileUploaderDropzone"]:hover,
[data-testid="stFileUploader"] section:hover {
    border-color: rgba(96, 165, 250, 0.9);
    background: radial-gradient(420px 160px at 50% 0%, rgba(79, 140, 255, 0.20), transparent 70%), rgba(79, 70, 160, 0.10);
}

[data-testid="stChatMessage"] {
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.8rem;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: rgba(17, 26, 46, 0.78);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.18), rgba(79, 140, 255, 0.10));
    border-color: rgba(139, 92, 246, 0.38);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) { border-left: 3px solid var(--cyan); }

[data-testid="stChatInput"] { border-radius: var(--radius); }
[data-testid="stChatInput"]:focus-within { box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.3), 0 12px 36px rgba(99, 102, 241, 0.2); }

[data-testid="stAlert"] { border-radius: 12px; }

[data-testid="stMetric"] {
    padding: 0.8rem 1rem;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface);
}

hr { border-color: rgba(148, 163, 184, 0.14); }

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: #0B1020; }
::-webkit-scrollbar-thumb { border-radius: 10px; background: #343D5D; }
::-webkit-scrollbar-thumb:hover { background: #7560BD; }

@media (max-width: 900px) {
    .id-hero { grid-template-columns: 1fr; padding: 1.8rem; border-radius: 20px; }
    .id-hero-art { display: none; }
    .id-health { grid-template-columns: 1fr; }
    .id-compare-docs { grid-template-columns: 1fr; }
}
@media (max-width: 768px) {
    .block-container { padding: 3.6rem 1rem 2rem 1rem; }
    .id-doc { flex-wrap: wrap; }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; }
}

</style>
"""

st.markdown(DESIGN_SYSTEM_CSS, unsafe_allow_html=True)


# ============================================================
# 7. DISPLAY HELPERS
# ============================================================
# These functions only draw things. Any text that comes from a file,
# a user or an AI model is passed through esc() first, so it can
# never be mistaken for HTML.

def esc(value):
    """Escape text so it is safe to place inside HTML."""

    text = html.escape(str(value), quote=True)

    # Real line breaks inside an HTML block can make Markdown end the
    # block early, so line breaks are written as character references.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    return text.replace("\n", "&#10;")


def show_html(markup):
    """Render an HTML string (must not contain blank lines)."""

    st.markdown(markup, unsafe_allow_html=True)


ICONS = {
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8M8 17h5"/>',
    "layers": '<path d="M12 2 2 7l10 5 10-5-10-5z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "sparkle": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 15l.7 1.8 1.8.7-1.8.7L19 20l-.7-1.8-1.8-.7 1.8-.7z"/>',
    "chat": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 12h10"/>',
    "compare": '<path d="M16 3h5v5M8 21H3v-5"/><path d="m21 3-7 7M3 21l7-7"/>',
    "upload": '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
}


def icon_svg(name):
    """Return a small inline SVG icon (stroke icons, 24x24)."""

    path = ICONS.get(name, ICONS["file"])

    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{path}</svg>'
    )


ACTION_BAR_HTML = """
<style>
  html, body { margin: 0; background: transparent; }
  body { font-family: "Inter", "Segoe UI", system-ui, sans-serif; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; padding: 2px; }
  button {
    cursor: pointer; height: 46px; padding: 0 22px;
    border-radius: 12px; font: 600 14px "Inter", "Segoe UI", system-ui, sans-serif;
    transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease;
  }
  button:hover { transform: translateY(-1px); }
  button:focus-visible { outline: 2px solid #38BDF8; outline-offset: 2px; }
  .primary {
    border: 1px solid rgba(167,139,250,.6); color: #fff;
    background: linear-gradient(110deg, #7C4DDB, #4F7BEA);
    box-shadow: 0 8px 24px rgba(99,102,241,.38);
  }
  .primary:hover { box-shadow: 0 12px 30px rgba(99,102,241,.55); }
  .ghost { border: 1px solid rgba(148,163,184,.32); color: #F8FAFC; background: #18233B; }
  .ghost:hover { border-color: #8B5CF6; }
</style>
<div class="row">
  __BUTTONS__
</div>
<script>
  document.querySelectorAll("button").forEach(function (button) {
    button.addEventListener("click", function () {
      try {
        var tabs = window.parent.document.querySelectorAll('[role="tab"]');
        for (var i = 0; i < tabs.length; i++) {
          if (tabs[i].textContent.trim() === button.dataset.tab) { tabs[i].click(); break; }
        }
      } catch (error) { /* the tab bar above still works */ }
    });
  });
</script>
"""


def render_action_bar(has_documents):
    """Draw quick-action buttons that open the matching tab."""

    if has_documents:
        buttons = (
            ("Ask AI", "Ask a question", "primary"),
            ("Summaries", "Summarize a document", "ghost"),
            ("Compare", "Compare documents", "ghost"),
            ("Documents", "Add more documents", "ghost"),
        )
    else:
        buttons = (
            ("Documents", "Upload documents", "primary"),
            ("Ask AI", "Open Ask AI", "ghost"),
        )

    markup = "".join(
        f'<button class="{style}" data-tab="{tab}">{label}</button>'
        for tab, label, style in buttons
    )

    page_html = ACTION_BAR_HTML.replace("__BUTTONS__", markup)

    # Newer Streamlit versions replace components.html with st.iframe.
    # Try the modern call first, then the older one. If neither exists,
    # the app simply shows no quick-action buttons (the tabs still work).
    try:
        if hasattr(st, "iframe"):
            st.iframe(page_html, height=58)
        else:
            components.html(page_html, height=58)

    except Exception:
        pass



def file_type_label(filename):
    """Return a short label such as PDF or DOCX."""

    extension = Path(str(filename)).suffix.lower().lstrip(".")

    return extension.upper()[:4] if extension else "FILE"


def doc_type_class(filename):
    """Return the CSS class that colors PDF and DOCX icons differently."""

    return "t-pdf" if str(filename).lower().endswith(".pdf") else "t-docx"


def badge(text, tone=""):
    """Return the HTML for a small status badge."""

    css_class = f"id-badge id-badge-{tone}" if tone else "id-badge"

    return f'<span class="{css_class}">{esc(text)}</span>'


def section_header(title, subtitle=""):
    """Draw a section title with an optional description."""

    sub = (
        f'<div class="id-section-sub">{esc(subtitle)}</div>'
        if subtitle
        else ""
    )

    show_html(
        '<div class="id-section">'
        f'<div class="id-section-title">{esc(title)}</div>'
        f"{sub}</div>"
    )


def report_label(text):
    """Draw a small uppercase label above a report block."""

    show_html(f'<div class="id-report-label">{esc(text)}</div>')


def empty_state(title, text, icon="file"):
    """Draw a friendly empty state."""

    show_html(
        '<div class="id-empty">'
        f'<div class="id-empty-icon">{icon_svg(icon)}</div>'
        f'<div class="id-empty-title">{esc(title)}</div>'
        f'<div class="id-empty-text">{esc(text)}</div>'
        "</div>"
    )


def render_stat_grid(stats):
    """Draw a responsive row of (label, value, hint, icon) stat cards."""

    cards = "".join(
        '<div class="id-stat">'
        f'<div class="id-stat-icon">{icon_svg(icon)}</div>'
        f'<div class="id-stat-label">{esc(label)}</div>'
        f'<div class="id-stat-value">{esc(value)}</div>'
        f'<div class="id-stat-hint">{esc(hint)}</div>'
        "</div>"
        for label, value, hint, icon in stats
    )

    show_html(f'<div class="id-stat-grid">{cards}</div>')


def ring_card_html(index, title, done, total, text):
    """Return a progress ring card built from real counts."""

    circumference = 2 * 3.14159 * 34
    percent = (done / total) if total else 0
    dash = circumference * max(0.0, min(1.0, percent))
    center = f"{done}/{total}" if total else "–"

    return (
        '<div class="id-ring-card">'
        '<svg class="id-ring" viewBox="0 0 80 80" aria-hidden="true">'
        f'<defs><linearGradient id="idring{index}" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#8B5CF6"/>'
        '<stop offset="1" stop-color="#38BDF8"/></linearGradient></defs>'
        '<circle class="id-ring-bg" cx="40" cy="40" r="34"/>'
        f'<circle class="id-ring-fg" cx="40" cy="40" r="34" stroke="url(#idring{index})" '
        f'stroke-dasharray="{dash:.1f} {circumference:.1f}" stroke-opacity="{1 if done else 0}" transform="rotate(-90 40 40)"/>'
        f'<text class="id-ring-num" x="40" y="41">{esc(center)}</text>'
        "</svg>"
        "<div>"
        f'<div class="id-ring-title">{esc(title)}</div>'
        f'<div class="id-ring-text">{esc(text)}</div>'
        "</div></div>"
    )


HERO_ART_SVG = (
    '<svg class="id-art" viewBox="0 0 440 320" aria-hidden="true">'
    "<defs>"
    '<linearGradient id="idga" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#8B5CF6"/><stop offset="1" stop-color="#38BDF8"/></linearGradient>'
    '<linearGradient id="idgb" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#1F2C4E"/><stop offset="1" stop-color="#111A2E"/></linearGradient>'
    "</defs>"
    '<g class="id-float-a">'
    '<rect x="14" y="46" width="196" height="246" rx="18" fill="url(#idgb)" stroke="rgba(148,163,184,0.30)"/>'
    '<rect x="36" y="72" width="96" height="11" rx="5.5" fill="rgba(148,163,184,0.42)"/>'
    '<rect x="36" y="100" width="150" height="7" rx="3.5" fill="rgba(148,163,184,0.22)"/>'
    '<rect x="36" y="118" width="132" height="7" rx="3.5" fill="rgba(148,163,184,0.22)"/>'
    '<rect x="28" y="140" width="168" height="20" rx="6" fill="url(#idga)" opacity="0.30"/>'
    '<rect x="36" y="146" width="140" height="8" rx="4" fill="#C4B5FD"/>'
    '<rect x="36" y="176" width="148" height="7" rx="3.5" fill="rgba(148,163,184,0.22)"/>'
    '<rect x="36" y="194" width="120" height="7" rx="3.5" fill="rgba(148,163,184,0.22)"/>'
    '<rect x="28" y="216" width="168" height="20" rx="6" fill="url(#idga)" opacity="0.20"/>'
    '<rect x="36" y="222" width="110" height="8" rx="4" fill="#9CC0FF"/>'
    '<rect x="36" y="252" width="138" height="7" rx="3.5" fill="rgba(148,163,184,0.22)"/>'
    "</g>"
    '<path class="id-flow" d="M198 150 C 224 150, 222 138, 250 138" stroke="url(#idga)" stroke-width="2" fill="none" stroke-dasharray="5 4"/>'
    '<path class="id-flow" d="M198 226 C 226 226, 224 232, 252 232" stroke="url(#idga)" stroke-width="2" fill="none" stroke-dasharray="5 4"/>'
    '<g class="id-float-b">'
    '<rect x="244" y="62" width="186" height="214" rx="18" fill="url(#idgb)" stroke="rgba(167,139,250,0.55)"/>'
    '<circle cx="272" cy="94" r="13" fill="url(#idga)"/>'
    '<rect x="294" y="86" width="74" height="9" rx="4.5" fill="rgba(248,250,252,0.75)"/>'
    '<rect x="294" y="101" width="46" height="6" rx="3" fill="rgba(148,163,184,0.4)"/>'
    '<rect x="264" y="130" width="148" height="8" rx="4" fill="rgba(226,232,240,0.55)"/>'
    '<rect x="264" y="148" width="130" height="8" rx="4" fill="rgba(226,232,240,0.38)"/>'
    '<rect x="264" y="166" width="142" height="8" rx="4" fill="rgba(226,232,240,0.38)"/>'
    '<rect x="264" y="184" width="86" height="8" rx="4" fill="rgba(226,232,240,0.28)"/>'
    '<rect x="262" y="218" width="76" height="26" rx="13" fill="rgba(79,140,255,0.16)" stroke="rgba(79,140,255,0.7)"/>'
    '<circle cx="277" cy="231" r="5" fill="#7DB4FF"/>'
    '<rect x="287" y="228" width="40" height="6" rx="3" fill="#9CC0FF"/>'
    '<rect x="346" y="218" width="60" height="26" rx="13" fill="rgba(139,92,246,0.16)" stroke="rgba(139,92,246,0.7)"/>'
    '<circle cx="361" cy="231" r="5" fill="#B79BFF"/>'
    '<rect x="371" y="228" width="26" height="6" rx="3" fill="#CDBBFF"/>'
    "</g>"
    '<circle cx="232" cy="40" r="3" fill="#67E8F9"/>'
    '<circle cx="420" cy="36" r="2.5" fill="#C4B5FD"/>'
    '<circle cx="12" cy="24" r="2" fill="#7DB4FF"/>'
    "</svg>"
)


def document_row_html(
    filename,
    details,
    workspace_id,
    has_summary=False,
    has_extraction=False
):
    """Return the HTML for one document row using real metadata."""

    meta_parts = [
        f"{details.get('pages', 0)} pages",
        f"{details.get('chunks', 0)} chunks"
    ]

    file_info = get_archived_file_info(workspace_id, filename)

    if file_info:
        meta_parts.append(format_file_size(file_info["size"]))
        meta_parts.append(
            "Added " + format_relative_time(file_info["modified"])
        )

    badges = badge("Indexed", "ok")

    if has_summary:
        badges += badge("Summary saved", "violet")

    if has_extraction:
        badges += badge("Extracted", "info")

    return (
        '<div class="id-doc">'
        f'<div class="id-doc-type {doc_type_class(filename)}">{esc(file_type_label(filename))}</div>'
        '<div class="id-doc-main">'
        f'<div class="id-doc-name" title="{esc(filename)}">{esc(filename)}</div>'
        f'<div class="id-doc-meta">{esc(" · ".join(meta_parts))}</div>'
        "</div>"
        f'<div class="id-doc-badges">{badges}</div>'
        "</div>"
    )


def render_selected_files(uploaded_files):
    """Draw the files the user has chosen but not yet processed."""

    rows = ""

    for uploaded_file in uploaded_files:
        size_text = (
            format_file_size(uploaded_file.size)
            if uploaded_file.size
            else "Unknown size"
        )

        rows += (
            '<div class="id-doc">'
            f'<div class="id-doc-type {doc_type_class(uploaded_file.name)}">{esc(file_type_label(uploaded_file.name))}</div>'
            '<div class="id-doc-main">'
            f'<div class="id-doc-name">{esc(uploaded_file.name)}</div>'
            f'<div class="id-doc-meta">{esc(size_text)}</div>'
            "</div>"
            f'<div class="id-doc-badges">{badge("Ready to process", "warn")}</div>'
            "</div>"
        )

    show_html(rows)


def render_sources(sources):
    """Draw source references as evidence rows."""

    rows = ""

    for source in sources:

        if not isinstance(source, dict):
            continue

        filename = source.get("source", "Unknown")
        page = source.get("page", 0)
        document_id = source.get("document_id", "Unknown")

        page_badge = (
            badge(f"Page {page}", "info") if page else ""
        )

        rows += (
            '<div class="id-source">'
            f'{badge(file_type_label(filename), "violet")}'
            f'<div class="id-source-name" title="{esc(filename)}">{esc(filename)}</div>'
            f"{page_badge}"
            f'<span class="id-mono">{esc(document_id)}</span>'
            "</div>"
        )

    if rows:
        show_html(rows)


def as_text_list(value):
    """Turn a value from a model result into a list of text items."""

    if value is None:
        return []

    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item).strip()]

    text = str(value)

    return [text] if text.strip() else []


def display_summary(summary):
    """Display a structured document summary as a report."""

    if not isinstance(summary, dict):
        st.warning("The saved summary has an invalid format.")
        return

    report_label("Document overview")

    show_html(
        '<div class="id-callout">'
        + esc(summary.get("summary", "No overview available."))
        + "</div>"
    )

    report_label("Key points")

    points = as_text_list(summary.get("key_points", []))

    if points:
        show_html(
            "".join(
                '<div class="id-point">'
                f'<div class="id-point-num">{number:02d}</div>'
                f"<div>{esc(point)}</div>"
                "</div>"
                for number, point in enumerate(points, start=1)
            )
        )

    else:
        st.caption("No key points available.")

    report_label("Important topics")

    topics = as_text_list(summary.get("important_topics", []))

    if topics:
        show_html(
            '<div class="id-topic-row">'
            + "".join(
                f'<span class="id-topic">{esc(topic)}</span>'
                for topic in topics
            )
            + "</div>"
        )

    else:
        st.caption("No important topics available.")

    report_label("Conclusion")

    show_html(
        '<div class="id-callout blue">'
        + esc(summary.get("conclusion", "No conclusion available."))
        + "</div>"
    )


def display_extraction_results(results):
    """Display extracted information with merged page references."""

    categories = {
        "entities": "Entities",
        "risks": "Risks",
        "recommendations": "Recommendations",
        "security_controls": "Security Controls"
    }

    if not isinstance(results, dict):
        st.warning("Invalid extraction results.")
        return

    for category, heading in categories.items():
        items = results.get(category, [])

        count = len(items) if isinstance(items, list) else 0

        show_html(
            '<div class="id-report-label">'
            f"{esc(heading)} &nbsp;{badge(str(count), 'violet')}"
            "</div>"
        )

        if not isinstance(items, list) or not items:
            st.caption("No items identified in this category.")
            continue

        for index, item in enumerate(items, start=1):

            if not isinstance(item, dict):
                st.write(f"{index}. {item}")
                continue

            value = (
                item.get("value")
                or item.get("name")
                or item.get("entity")
                or item.get("control")
                or item.get("risk")
                or item.get("recommendation")
                or "Extracted item"
            )

            value = str(value)

            label = value if len(value) <= 110 else value[:107] + "..."

            with st.expander(f"{index}. {label}"):

                if len(value) > 110:
                    st.write(value)

                entity_type = item.get("type")

                if entity_type:
                    show_html(
                        '<div class="id-kv">'
                        '<span class="id-kv-key">Type</span>'
                        f"{badge(entity_type, 'violet')}</div>"
                    )

                # Copy the lists so the saved results are never modified.
                pages = item.get("pages", [])

                if not isinstance(pages, list):
                    pages = [pages] if pages else []

                pages = list(pages)

                single_page = item.get("page")

                if single_page is not None:
                    pages.append(single_page)

                unique_pages = []

                for page in pages:
                    if page is None:
                        continue

                    page = str(page).strip()

                    if page and page not in unique_pages:
                        unique_pages.append(page)

                evidence_list = item.get("evidence_list", [])

                if not isinstance(evidence_list, list):
                    evidence_list = (
                        [evidence_list] if evidence_list else []
                    )

                evidence_list = list(evidence_list)

                single_evidence = item.get("evidence")

                if (
                    isinstance(single_evidence, str)
                    and single_evidence.strip()
                ):
                    evidence_list.append(single_evidence)

                unique_evidence = []

                for evidence_item in evidence_list:

                    if isinstance(evidence_item, dict):

                        evidence = (
                            evidence_item.get("evidence")
                            or evidence_item.get("text")
                            or ""
                        )

                        evidence_page = (
                            evidence_item.get("page")
                            or evidence_item.get("pages")
                        )

                        if evidence_page is not None:
                            page_values = (
                                evidence_page
                                if isinstance(evidence_page, list)
                                else [evidence_page]
                            )

                            for page in page_values:
                                page = str(page).strip()

                                if page and page not in unique_pages:
                                    unique_pages.append(page)

                    else:
                        evidence = str(evidence_item)

                    evidence = evidence.strip()

                    if evidence and evidence not in unique_evidence:
                        unique_evidence.append(evidence)

                if unique_pages:
                    show_html(
                        '<div class="id-kv">'
                        '<span class="id-kv-key">Pages</span>'
                        + "".join(
                            badge(f"Page {page}", "info")
                            for page in unique_pages
                        )
                        + "</div>"
                    )

                else:
                    st.caption("Page reference unavailable.")

                if unique_evidence:
                    show_html(
                        '<div class="id-kv">'
                        '<span class="id-kv-key">Supporting evidence</span>'
                        "</div>"
                        + "".join(
                            f'<div class="id-evidence">{esc(evidence)}</div>'
                            for evidence in unique_evidence
                        )
                    )

                else:
                    st.caption("No supporting evidence available.")


def render_comparison_result(result):
    """Display comparison and evidence information."""

    if not isinstance(result, dict):
        st.warning("The comparison returned an invalid result.")
        return

    section_header("Comparison result")

    similarity = result.get("document_similarity", {})

    if not isinstance(similarity, dict):
        similarity = {}

    percentage = similarity.get("similarity_percentage")

    classification = similarity.get(
        "classification",
        "Not available"
    )

    if isinstance(percentage, (int, float)):

        clamped = max(0.0, min(100.0, float(percentage)))

        show_html(
            '<div class="id-stat-grid">'
            '<div class="id-stat">'
            '<div class="id-stat-label">Whole-document similarity</div>'
            f'<div class="id-stat-value">{percentage:.1f}%</div>'
            '<div class="id-gauge">'
            f'<div class="id-gauge-fill" style="width:{clamped:.1f}%"></div>'
            "</div></div>"
            '<div class="id-stat">'
            '<div class="id-stat-label">Classification</div>'
            f'<div class="id-stat-value" style="font-size:1.35rem">{esc(classification)}</div>'
            '<div class="id-stat-hint">Text similarity, not factual agreement</div>'
            "</div></div>"
        )

        st.caption(
            "This percentage measures similarity between normalized "
            "extracted document text. It does not measure semantic "
            "or factual agreement."
        )

        if similarity.get("is_exact_duplicate"):
            st.success(
                "Exact duplicate detected after text normalization."
            )

    with st.container(border=True):
        st.markdown(
            result.get("answer", "No comparison answer available.")
        )

    validation = result.get("citation_validation", {})

    if not isinstance(validation, dict):
        validation = {}

    report_label("Evidence mapping")

    if validation.get("all_evidence_mapped"):
        st.success(
            validation.get("status", "Evidence mapping passed.")
        )
    else:
        st.warning(
            validation.get("status", "Evidence mapping needs review.")
        )

    st.caption(
        f"{validation.get('mapped_evidence', 0)} of "
        f"{validation.get('total_evidence', 0)} passages "
        "have source metadata."
    )

    evidence = result.get("evidence", [])

    if evidence:
        with st.expander("Inspect retrieved evidence"):

            for item in evidence:

                if not isinstance(item, dict):
                    continue

                page_text = item.get("page", "N/A")

                show_html(
                    '<div class="id-source">'
                    f'{badge(item.get("evidence_id", "N/A"), "violet")}'
                    f'<div class="id-source-name">{esc(item.get("source", "Unknown source"))}</div>'
                    f'{badge("Page " + str(page_text), "info")}'
                    f'<span class="id-mono">{esc(item.get("document_id", "Unknown"))}</span>'
                    "</div>"
                    f'<div class="id-evidence">{esc(item.get("content", ""))}</div>'
                )


# ============================================================
# 8. REFRESH ACTIVE WORKSPACE DATA
# ============================================================

active_workspace_id = st.session_state.active_workspace_id

active_workspace = get_workspace(active_workspace_id)

if not active_workspace:
    st.error("The active workspace could not be found.")
    st.stop()

processed_documents = get_stored_documents(
    active_workspace_id
)

st.session_state.processed_documents = processed_documents

total_pages = sum(
    item["pages"]
    for item in processed_documents.values()
)

total_chunks = sum(
    item["chunks"]
    for item in processed_documents.values()
)

document_count = len(processed_documents)

workspace_conversations_list = list_conversations(
    workspace_id=active_workspace_id
)


# ============================================================
# 9. SIDEBAR AND WORKSPACE MANAGEMENT
# ============================================================

with st.sidebar:

    show_html(
        '<div class="id-brand">'
        f'<div class="id-brand-mark">{icon_svg("sparkle")}</div>'
        "<div>"
        '<div class="id-brand-name">IntelliDocs AI</div>'
        '<div class="id-brand-tag">DOCUMENT INTELLIGENCE</div>'
        "</div></div>"
    )

    show_html('<div class="id-side-label">System status</div>')

    if check_ollama_status():
        show_html(
            '<div class="id-status"><span class="id-dot"></span>'
            "Ollama AI engine<small>Online</small></div>"
        )

    else:
        show_html(
            '<div class="id-status"><span class="id-dot off"></span>'
            "Ollama AI engine<small>Offline</small></div>"
        )

        st.caption(
            "Start Ollama to generate answers, summaries and comparisons."
        )

    show_html('<div class="id-side-label">Workspace statistics</div>')

    show_html(
        f'<div class="id-side-row"><span>Documents</span><strong>{document_count}</strong></div>'
        f'<div class="id-side-row"><span>Total pages</span><strong>{total_pages}</strong></div>'
        f'<div class="id-side-row"><span>Total chunks</span><strong>{total_chunks}</strong></div>'
        f'<div class="id-side-row"><span>Saved summaries</span><strong>{len(st.session_state.document_summaries)}</strong></div>'
        f'<div class="id-side-row"><span>Saved conversations</span><strong>{len(workspace_conversations_list)}</strong></div>'
    )


# ============================================================
# 10. PAGE HEADER AND NOTICES
# ============================================================

workspaces = list_workspaces()

workspace_lookup = {
    item["id"]: item["name"]
    for item in workspaces
}

workspace_initial = (active_workspace["name"].strip()[:1] or "W").upper()

bar_card_col, bar_switch_col = st.columns([1.15, 1])

with bar_card_col:

    show_html(
        '<div class="id-ws-card id-ws-main">'
        f'<div class="id-ws-avatar">{esc(workspace_initial)}</div>'
        "<div>"
        '<div class="id-ws-label">Active workspace</div>'
        f'<div class="id-ws-name">{esc(active_workspace["name"])}</div>'
        f'<div class="id-ws-meta">{document_count} document{"s" if document_count != 1 else ""}'
        f' · {len(workspace_conversations_list)} chat{"s" if len(workspace_conversations_list) != 1 else ""}</div>'
        "</div></div>"
    )

with bar_switch_col:

    st.selectbox(
        "Switch workspace",
        options=list(workspace_lookup.keys()),
        format_func=lambda workspace_id: workspace_lookup[
            workspace_id
        ],
        key="workspace_selector",
        on_change=switch_workspace
    )

if st.session_state.workspace_action_message:
    st.success(st.session_state.workspace_action_message)
    st.session_state.workspace_action_message = None

if st.session_state.workspace_action_error:
    st.error(
        "Workspace operation failed: "
        + st.session_state.workspace_action_error
    )
    st.session_state.workspace_action_error = None

with st.expander("Manage workspaces: create, rename or delete"):

    create_col, rename_col, delete_col = st.columns(3)

    with create_col:

        st.markdown("##### Create")

        st.text_input(
            "Workspace name",
            key="new_workspace_name"
        )

        st.button(
            "Create Workspace",
            key="create_workspace_button",
            type="primary",
            use_container_width=True,
            on_click=create_workspace_callback
        )

    with rename_col:

        st.markdown("##### Rename")

        if active_workspace_id == DEFAULT_WORKSPACE_ID:
            st.info("The Default Workspace cannot be renamed.")

        else:
            # The key contains the workspace ID so the box always starts
            # with the name of the workspace that is currently open.
            renamed_workspace_name = st.text_input(
                "New workspace name",
                value=active_workspace["name"],
                key=f"renamed_workspace_name_{active_workspace_id}"
            )

            if st.button(
                "Rename Active Workspace",
                key="rename_workspace_button",
                use_container_width=True
            ):

                try:
                    rename_workspace(
                        active_workspace_id,
                        renamed_workspace_name.strip()
                    )

                    st.session_state.workspace_action_message = (
                        "Workspace renamed successfully."
                    )

                    st.rerun()

                except Exception as error:
                    st.session_state.workspace_action_error = str(error)
                    st.rerun()

    with delete_col:

        st.markdown("##### Delete")

        st.caption(
            "Only empty workspaces can be deleted. "
            "The Default Workspace cannot be deleted."
        )

        if active_workspace_id == DEFAULT_WORKSPACE_ID:
            st.info("The Default Workspace is protected.")

        else:
            st.button(
                "Delete Active Workspace",
                key="delete_workspace_button",
                use_container_width=True,
                on_click=delete_active_workspace_callback
            )

# Messages queued before a rerun are shown here, above the tabs,
# so they stay visible whichever tab is open.
flash_messages = list(st.session_state.flash_messages)
st.session_state.flash_messages = []

for flash_level, flash_text in flash_messages:

    if flash_level == "success":
        st.success(flash_text)

    elif flash_level == "warning":
        st.warning(flash_text)

    else:
        st.error(flash_text)

(
    tab_overview,
    tab_documents,
    tab_chat,
    tab_summaries,
    tab_extraction,
    tab_compare
) = st.tabs([
    "Overview",
    "Documents",
    "Ask AI",
    "Summaries",
    "Extraction",
    "Compare"
])


# ============================================================
# 11. TAB: OVERVIEW
# ============================================================

with tab_overview:

    trust_items = [
        "Answers cite their sources",
        "Isolated workspaces",
        "PDF and DOCX support"
    ]

    show_html(
        '<div class="id-hero">'
        "<div>"
        '<div class="id-eyebrow">Document intelligence platform</div>'
        '<h1>Ask your documents.<br><span class="id-grad">Verify every answer.</span></h1>'
        "<p>Upload PDF and DOCX files, ask questions in natural language, "
        "generate summaries, extract structured information and compare "
        "documents. Answers are built from passages retrieved from your "
        "documents, with their sources shown alongside.</p>"
        '<div class="id-trust">'
        + "".join(
            f'<span class="id-trust-item"><i></i>{esc(item)}</span>'
            for item in trust_items
        )
        + "</div></div>"
        f'<div class="id-hero-art">{HERO_ART_SVG}</div>'
        "</div>"
    )

    render_action_bar(document_count > 0)

    render_stat_grid([
        (
            "Documents",
            document_count,
            "Indexed in this workspace",
            "file"
        ),
        ("Pages", total_pages, "Across all documents", "layers"),
        ("Indexed chunks", total_chunks, "Searchable passages", "grid"),
        (
            "Summaries",
            len(st.session_state.document_summaries),
            "Saved for this workspace",
            "sparkle"
        ),
        (
            "Conversations",
            len(workspace_conversations_list),
            "Saved in this workspace",
            "chat"
        )
    ])

    chat_messages_now = st.session_state.chat_history

    has_question = document_count > 0 and any(
        message.get("role") == "user"
        for message in chat_messages_now
    )

    has_sources = has_question and any(
        message.get("role") == "assistant" and message.get("sources")
        for message in chat_messages_now
    )

    workflow_steps = [
        (
            "1",
            "Upload",
            "Add PDF or DOCX files in the Documents tab.",
            document_count > 0
        ),
        (
            "2",
            "Ask",
            "Question your documents in the Ask AI tab.",
            has_question
        ),
        (
            "3",
            "Verify",
            "Open the source references under each answer.",
            has_sources
        )
    ]

    first_open_step = next(
        (
            index
            for index, step in enumerate(workflow_steps)
            if not step[3]
        ),
        None
    )

    step_markup = ""

    for index, (number, title, text, done) in enumerate(workflow_steps):

        css_class = "id-step"

        if done:
            css_class += " done"

        elif index == first_open_step:
            css_class += " current"

        step_markup += (
            f'<div class="{css_class}">'
            f'<div class="id-step-num">{"✓" if done else number}</div>'
            "<div>"
            f'<div class="id-step-title">{esc(title)}</div>'
            f'<div class="id-step-text">{esc(text)}</div>'
            "</div></div>"
        )

    show_html(f'<div class="id-steps">{step_markup}</div>')

    overview_left, overview_right = st.columns([1.25, 1])

    with overview_left:

        section_header(
            "Documents",
            "Everything indexed in the active workspace."
        )

        if processed_documents:

            rows = ""

            for filename, details in processed_documents.items():

                extraction_key = (
                    f"{active_workspace_id}_{details['document_id']}"
                )

                rows += document_row_html(
                    filename,
                    details,
                    active_workspace_id,
                    has_summary=(
                        details["document_id"]
                        in st.session_state.document_summaries
                    ),
                    has_extraction=(
                        extraction_key
                        in st.session_state.document_extraction_results
                    )
                )

            show_html(rows)

        else:
            empty_state(
                "No documents yet",
                "Use Upload documents above to add a PDF or DOCX file "
                "and start building this workspace.",
                icon="upload"
            )

    with overview_right:

        section_header(
            "Workspace health",
            "How much of this workspace has been analyzed."
        )

        summarized_count = sum(
            1
            for details in processed_documents.values()
            if details["document_id"] in st.session_state.document_summaries
        )

        extracted_count = sum(
            1
            for details in processed_documents.values()
            if (
                f"{active_workspace_id}_{details['document_id']}"
                in st.session_state.document_extraction_results
            )
        )

        show_html(
            '<div class="id-health">'
            + ring_card_html(
                1,
                "Summaries",
                summarized_count,
                document_count,
                "documents with a saved summary"
            )
            + ring_card_html(
                2,
                "Extraction",
                extracted_count,
                document_count,
                "documents extracted this session"
            )
            + "</div>"
        )

        section_header(
            "Conversations",
            "Most recently updated first."
        )

        if workspace_conversations_list:

            rows = ""

            for conversation in workspace_conversations_list[:5]:

                scope_text = str(
                    conversation.get("scope_label", "")
                ).replace("🌐 ", "")

                is_active = (
                    conversation["id"]
                    == st.session_state.active_conversation_id
                )

                rows += (
                    f'<div class="id-convo{" active" if is_active else ""}">'
                    f'<div class="id-convo-title">{esc(conversation.get("title", "Conversation"))}</div>'
                    f'<div class="id-convo-meta">{esc(scope_text)} · '
                    f'{esc(format_relative_time(conversation.get("updated_at")))}</div>'
                    "</div>"
                )

            show_html(rows)

            if len(workspace_conversations_list) > 5:
                st.caption(
                    f"Showing 5 of {len(workspace_conversations_list)} "
                    "conversations. Use the selector in the Ask AI tab "
                    "to open any of them."
                )

        else:
            empty_state(
                "No conversations yet",
                "Conversations appear here once you ask a question.",
                icon="chat"
            )

    section_header("What you can do")

    capabilities = [
        (
            "search",
            "Ask questions",
            "Chat with one document or the whole workspace and see the "
            "sources behind each answer."
        ),
        (
            "sparkle",
            "Summarize",
            "Generate an overview, key points, important topics and a "
            "conclusion."
        ),
        (
            "scan",
            "Extract",
            "Pull out entities, risks, recommendations and security "
            "controls with page evidence."
        ),
        (
            "compare",
            "Compare",
            "Compare two documents and inspect the retrieved evidence "
            "behind the result."
        )
    ]

    show_html(
        '<div class="id-cap-grid">'
        + "".join(
            '<div class="id-cap">'
            f'<div class="id-stat-icon">{icon_svg(icon)}</div>'
            f'<div class="id-cap-title">{esc(title)}</div>'
            f'<div class="id-cap-text">{esc(text)}</div>'
            "</div>"
            for icon, title, text in capabilities
        )
        + "</div>"
    )


# ============================================================
# 12. TAB: DOCUMENTS (UPLOAD AND MANAGEMENT)
# ============================================================

with tab_documents:

    section_header(
        "Document workspace",
        "Upload documents, then manage what is indexed in this workspace."
    )

    upload_col, info_col = st.columns([1.5, 1])

    with upload_col:

        with st.container(border=True):

            st.markdown("#### Upload your documents")

            st.caption(
                f"Maximum file size: {MAX_UPLOAD_SIZE_MB} MB per document. "
                "Supported formats: PDF and DOCX."
            )

            uploaded_files = st.file_uploader(
                "Choose multiple PDF or DOCX files",
                type=["pdf", "docx"],
                accept_multiple_files=True,
                key=f"upload_{active_workspace_id}_{st.session_state.upload_nonce}"
            )

            if uploaded_files:

                st.caption(
                    f"{len(uploaded_files)} file(s) selected"
                )

                render_selected_files(uploaded_files)

                if st.button(
                    "Process All Documents",
                    type="primary",
                    use_container_width=True,
                    key="process_documents"
                ):

                    successful_files = 0
                    failed_files = 0
                    failure_messages = []
                    warning_messages = []

                    progress_bar = st.progress(0)

                    workspace_upload_dir = (
                        UPLOAD_DIR / active_workspace_id
                    )

                    workspace_upload_dir.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    for index, uploaded_file in enumerate(uploaded_files):

                        temporary_path = None

                        try:

                            with st.spinner(
                                f"Processing {uploaded_file.name}..."
                            ):

                                original_name = uploaded_file.name or ""
                                safe_filename = Path(original_name).name

                                if (
                                    not safe_filename
                                    or safe_filename in {".", ".."}
                                ):
                                    raise ValueError("Invalid filename.")

                                extension = Path(
                                    safe_filename
                                ).suffix.lower()

                                if extension not in {".pdf", ".docx"}:
                                    raise ValueError(
                                        "Only PDF and DOCX files are supported."
                                    )

                                file_size = uploaded_file.size

                                if file_size is None:
                                    file_size = len(
                                        uploaded_file.getbuffer()
                                    )

                                if file_size <= 0:
                                    raise ValueError(
                                        "The uploaded file is empty."
                                    )

                                if file_size > MAX_UPLOAD_SIZE_BYTES:
                                    raise ValueError(
                                        f"File exceeds the "
                                        f"{MAX_UPLOAD_SIZE_MB} MB limit."
                                    )

                                with tempfile.NamedTemporaryFile(
                                    mode="wb",
                                    suffix=extension,
                                    prefix="intellidocs_",
                                    dir=workspace_upload_dir,
                                    delete=False
                                ) as temporary_file:

                                    temporary_file.write(
                                        uploaded_file.getbuffer()
                                    )

                                    temporary_path = Path(
                                        temporary_file.name
                                    )

                                pages = extract_pages(temporary_path)

                                if not pages:
                                    raise ValueError(
                                        "No readable text found in this document."
                                    )

                                chunks, metadatas = chunk_pages(
                                    pages,
                                    source_name=safe_filename
                                )

                                if not chunks:
                                    raise ValueError(
                                        "No chunks were generated from this document."
                                    )

                                document_id = create_document_id(
                                    safe_filename
                                )

                                if not document_id:
                                    raise ValueError(
                                        "Could not generate a valid document ID."
                                    )

                                store_embeddings(
                                    chunks,
                                    metadatas,
                                    document_id=document_id,
                                    workspace_id=active_workspace_id
                                )

                                final_file_path = (
                                    workspace_upload_dir / safe_filename
                                )

                                archive_warning = None

                                try:
                                    os.replace(
                                        temporary_path,
                                        final_file_path
                                    )

                                    temporary_path = None

                                except OSError as archive_error:
                                    archive_warning = str(archive_error)

                                if (
                                    document_id
                                    in st.session_state.document_summaries
                                ):

                                    st.session_state.document_summaries.pop(
                                        document_id,
                                        None
                                    )

                                    try:
                                        save_summaries()

                                    except Exception as summary_error:
                                        warning_messages.append(
                                            f"{safe_filename}: indexed, but its "
                                            f"old summary could not be updated: "
                                            f"{summary_error}"
                                        )

                                extraction_key = (
                                    f"{active_workspace_id}_{document_id}"
                                )

                                st.session_state.document_extraction_results.pop(
                                    extraction_key,
                                    None
                                )

                                st.session_state.comparison_result = None
                                st.session_state.comparison_pair = None

                                successful_files += 1

                                if archive_warning:
                                    warning_messages.append(
                                        f"{safe_filename} was indexed, "
                                        f"but its original file could not be "
                                        f"archived: {archive_warning}"
                                    )

                        except Exception as error:

                            failed_files += 1

                            failure_messages.append(
                                f"Failed to process "
                                f"{uploaded_file.name}: {error}"
                            )

                        finally:

                            if (
                                temporary_path is not None
                                and temporary_path.exists()
                            ):

                                try:
                                    temporary_path.unlink()

                                except OSError as cleanup_error:
                                    warning_messages.append(
                                        "Could not remove temporary file: "
                                        f"{cleanup_error}"
                                    )

                        progress_bar.progress(
                            (index + 1) / len(uploaded_files)
                        )

                    if successful_files > 0:

                        # Messages are queued so they survive the rerun.
                        queue_flash(
                            "success",
                            f"Successfully processed "
                            f"{successful_files} document(s)."
                        )

                        for message in failure_messages:
                            queue_flash("error", message)

                        if failed_files > 0:
                            queue_flash(
                                "warning",
                                f"{failed_files} document(s) could not be "
                                "processed."
                            )

                        for message in warning_messages:
                            queue_flash("warning", message)

                        # A new uploader key empties the file list, so the
                        # same files are not processed twice by accident.
                        st.session_state.upload_nonce += 1

                        st.rerun()

                    else:
                        for message in failure_messages:
                            st.error(message)

                        for message in warning_messages:
                            st.warning(message)

                        st.error(
                            "No documents were processed successfully."
                        )

    with info_col:

        with st.container(border=True):

            st.markdown("#### How processing works")

            pipeline = [
                ("Extract", "Text is read from every page."),
                ("Chunk", "The text is split into searchable passages."),
                ("Embed", "Passages are indexed in the workspace vector store."),
                ("Retrieve", "Questions search only the active workspace.")
            ]

            show_html(
                '<div class="id-pipe">'
                + "".join(
                    '<div class="id-pipe-step">'
                    f'<div class="id-pipe-dot">{number}</div>'
                    "<div>"
                    f'<div class="id-pipe-title">{esc(title)}</div>'
                    f'<div class="id-pipe-text">{esc(text)}</div>'
                    "</div></div>"
                    for number, (title, text) in enumerate(pipeline, start=1)
                )
                + "</div>"
            )

    # ---------------- Indexed documents ----------------

    st.write("")

    section_header(
        "Indexed documents",
        "Documents available for questions, summaries, extraction "
        "and comparison."
    )

    if processed_documents:

        rows = ""

        for filename, details in processed_documents.items():

            extraction_key = (
                f"{active_workspace_id}_{details['document_id']}"
            )

            rows += document_row_html(
                filename,
                details,
                active_workspace_id,
                has_summary=(
                    details["document_id"]
                    in st.session_state.document_summaries
                ),
                has_extraction=(
                    extraction_key
                    in st.session_state.document_extraction_results
                )
            )

        show_html(rows)

    else:
        empty_state(
            "No documents indexed",
            "Upload a PDF or DOCX file above to begin.",
            icon="upload"
        )

    # ---------------- Document management ----------------

    st.write("")

    section_header(
        "Document management",
        "Manage documents indexed in the active workspace."
    )

    if processed_documents:

        with st.container(border=True):

            st.markdown("#### Remove a stored document")

            document_names = list(processed_documents.keys())

            selected_delete_filename = st.selectbox(
                "Select a document",
                options=document_names,
                key=f"document_to_delete_{active_workspace_id}"
            )

            selected_delete_id = processed_documents[
                selected_delete_filename
            ]["document_id"]

            st.info(
                f"Selected: {selected_delete_filename} "
                f"· {processed_documents[selected_delete_filename]['chunks']} chunks"
            )

            if st.button(
                "Prepare Document Deletion",
                use_container_width=True,
                key="prepare_document_deletion"
            ):

                st.session_state.pending_delete_document_id = (
                    selected_delete_id
                )

                st.session_state.pending_delete_filename = (
                    selected_delete_filename
                )

                st.rerun()

            pending_id = st.session_state.pending_delete_document_id
            pending_filename = st.session_state.pending_delete_filename

            if pending_id and pending_filename:

                st.warning(
                    f"Remove '{pending_filename}' from this workspace? "
                    "Its indexed chunks, embeddings and saved summary "
                    "will be deleted. The original uploaded file will remain."
                )

                confirm_col, cancel_col = st.columns(2)

                with confirm_col:

                    if st.button(
                        "Confirm Delete",
                        use_container_width=True,
                        key="confirm_document_deletion"
                    ):

                        try:

                            deleted_chunks = delete_document(
                                pending_id,
                                workspace_id=active_workspace_id
                            )

                            st.session_state.document_summaries.pop(
                                pending_id,
                                None
                            )

                            save_summaries()

                            extraction_key = (
                                f"{active_workspace_id}_{pending_id}"
                            )

                            st.session_state.document_extraction_results.pop(
                                extraction_key,
                                None
                            )

                            workspace_conversations = list_conversations(
                                workspace_id=active_workspace_id
                            )

                            for conversation in workspace_conversations:

                                if conversation.get("document_id") == pending_id:

                                    update_conversation_scope(
                                        conversation["id"],
                                        None,
                                        ALL_DOCUMENTS_SCOPE
                                    )

                                    if (
                                        conversation["id"]
                                        == st.session_state.active_conversation_id
                                    ):
                                        st.session_state.chat_search_scope = (
                                            ALL_DOCUMENTS_SCOPE
                                        )

                            st.session_state.pending_delete_document_id = None
                            st.session_state.pending_delete_filename = None

                            st.session_state.comparison_result = None
                            st.session_state.comparison_pair = None

                            st.session_state.processed_documents = (
                                get_stored_documents(active_workspace_id)
                            )

                            queue_flash(
                                "success",
                                f"Document removed successfully. "
                                f"{deleted_chunks} chunks deleted."
                            )

                            st.rerun()

                        except Exception as error:
                            st.error(
                                f"Document deletion failed: {error}"
                            )

                with cancel_col:

                    if st.button(
                        "Cancel",
                        use_container_width=True,
                        key="cancel_document_deletion"
                    ):

                        st.session_state.pending_delete_document_id = None
                        st.session_state.pending_delete_filename = None

                        st.rerun()

    else:
        empty_state(
            "Nothing to manage",
            "No documents are currently available to manage.",
            icon="file"
        )


# ============================================================
# 13. TAB: ASK AI
# ============================================================

with tab_chat:

    section_header(
        "AI chat workspace",
        "Conversations are saved separately inside each workspace."
    )

    saved_conversations = list_conversations(
        workspace_id=active_workspace_id
    )

    conversation_lookup = {
        item["id"]: item
        for item in saved_conversations
    }

    current_conversation_id = (
        st.session_state.active_conversation_id
    )

    if current_conversation_id not in conversation_lookup:

        conversations, current_conversation_id = (
            ensure_workspace_conversation(active_workspace_id)
        )

        st.session_state.active_conversation_id = current_conversation_id
        st.session_state.conversation_selector = current_conversation_id

        st.session_state.chat_history = get_messages(
            current_conversation_id
        )

        conversation_lookup = {
            item["id"]: item
            for item in conversations
        }

    if (
        st.session_state.conversation_selector
        not in conversation_lookup
    ):
        st.session_state.conversation_selector = current_conversation_id

    control_col1, control_col2, control_col3 = st.columns([3, 1, 1])

    with control_col1:

        st.selectbox(
            "Saved conversations",
            options=list(conversation_lookup.keys()),
            format_func=lambda conversation_id: conversation_lookup[
                conversation_id
            ]["title"],
            key="conversation_selector",
            on_change=switch_conversation
        )

    with control_col2:

        st.write("")

        st.button(
            "New Chat",
            key="new_conversation",
            type="primary",
            use_container_width=True,
            on_click=start_new_conversation
        )

    with control_col3:

        st.write("")

        st.button(
            "Delete Chat",
            key="delete_conversation",
            use_container_width=True,
            on_click=remove_current_conversation
        )

    # ---------------- Search scope ----------------

    if processed_documents:

        document_options = {
            ALL_DOCUMENTS_SCOPE: None
        }

        for filename, details in processed_documents.items():
            document_options[filename] = details["document_id"]

        scope_widget_key = f"chat_search_scope_{active_workspace_id}"

        # The scope dropdown keeps its own widget state. Whenever a
        # different conversation becomes active, point the dropdown at
        # that conversation's saved scope so one conversation's scope is
        # never written onto another.
        if (
            st.session_state.scope_widget_conversation
            != st.session_state.active_conversation_id
        ):
            saved_scope = get_conversation(
                st.session_state.active_conversation_id
            )

            desired_scope = (
                saved_scope.get("scope_label")
                if saved_scope
                else ALL_DOCUMENTS_SCOPE
            )

            if desired_scope not in document_options:
                desired_scope = ALL_DOCUMENTS_SCOPE

            st.session_state[scope_widget_key] = desired_scope

            st.session_state.scope_widget_conversation = (
                st.session_state.active_conversation_id
            )

        elif st.session_state.get(scope_widget_key) not in document_options:
            # For example, the scoped document was deleted.
            st.session_state[scope_widget_key] = ALL_DOCUMENTS_SCOPE

        selected_document = st.selectbox(
            "Search scope",
            options=list(document_options.keys()),
            help=(
                "Choose whether to search every document "
                "in this workspace or one specific document."
            ),
            key=scope_widget_key
        )

        st.session_state.chat_search_scope = selected_document

        selected_document_id = document_options[selected_document]

        active_conversation = get_conversation(
            st.session_state.active_conversation_id
        )

        if (
            active_conversation
            and (
                active_conversation.get("document_id")
                != selected_document_id
                or active_conversation.get("scope_label")
                != selected_document
            )
        ):

            update_conversation_scope(
                st.session_state.active_conversation_id,
                selected_document_id,
                selected_document
            )

    else:

        selected_document_id = None

        st.info(
            "Process at least one document to start asking questions."
        )

    # ---------------- Header and clear control ----------------

    chat_col, clear_col = st.columns([5, 1])

    with chat_col:
        st.markdown("#### Your conversation")

    with clear_col:

        if st.button(
            "Clear Chat",
            key="clear_chat",
            use_container_width=True
        ):
            clear_current_conversation()
            st.rerun()

    # ---------------- Chat history ----------------

    if not st.session_state.chat_history:

        empty_state(
            "Ask your first question",
            "Process a document, then ask something like "
            "\"What are the main points of this document?\" "
            "Every answer lists the sources it used.",
            icon="chat"
        )

    else:

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if (
                    message["role"] == "assistant"
                    and message.get("sources")
                ):

                    source_total = len(message["sources"])

                    with st.expander(
                        f"Source references ({source_total})"
                    ):
                        render_sources(message["sources"])

    # ---------------- Chat input, answer and retry ----------------

    question = st.chat_input(
        "Ask something about your documents..."
    )

    if question:

        question = question.strip()

        if not question:

            st.warning(
                "Please enter a question before submitting."
            )

        elif len(question) > MAX_CHAT_QUESTION_CHARS:

            st.warning(
                "Your question is too long. "
                f"Please enter no more than "
                f"{MAX_CHAT_QUESTION_CHARS:,} characters."
            )

        elif not processed_documents:

            st.warning(
                "Please upload and process at least one document first."
            )

        elif st.session_state.pending_chat_retry:

            st.warning(
                "Please retry or clear the previously failed question "
                "before submitting another question."
            )

        else:

            active_id = st.session_state.active_conversation_id

            try:

                add_message(
                    active_id,
                    "user",
                    question
                )

                st.session_state.chat_history = get_messages(
                    active_id
                )

                st.session_state.pending_chat_retry = {
                    "question": question,
                    "conversation_id": active_id,
                    "document_id": selected_document_id,
                    "workspace_id": active_workspace_id
                }

                st.session_state.pending_chat_error = None

                with st.spinner(
                    "Searching your workspace documents..."
                ):
                    retry_pending_chat_answer()

                st.rerun()

            except Exception as error:

                st.session_state.pending_chat_error = str(error)

                st.rerun()

    pending = st.session_state.pending_chat_retry

    if pending:

        same_conversation = (
            pending["conversation_id"]
            == st.session_state.active_conversation_id
        )

        same_workspace = (
            pending["workspace_id"]
            == st.session_state.active_workspace_id
        )

        if same_conversation and same_workspace:

            with st.container(border=True):

                st.markdown("#### Answer generation interrupted")

                if st.session_state.pending_chat_error:
                    st.error(st.session_state.pending_chat_error)

                st.caption(
                    "Your question is saved. Once Ollama is available, "
                    "you can retry without submitting the question again."
                )

                if st.button(
                    "Retry Answer",
                    key="retry_failed_answer",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "Retrying answer generation..."
                        ):
                            retry_pending_chat_answer()

                        st.success(
                            "Answer generated successfully!"
                        )

                        st.rerun()

                    except Exception as error:

                        st.session_state.pending_chat_error = str(error)

                        st.error(
                            f"Retry failed: {error}"
                        )


# ============================================================
# 14. TAB: SUMMARIES
# ============================================================

with tab_summaries:

    section_header(
        "Document summaries",
        "Generate structured AI summaries of documents in this workspace."
    )

    if processed_documents:

        summary_filename = st.selectbox(
            "Document",
            options=list(processed_documents.keys()),
            key=f"summary_document_{active_workspace_id}"
        )

        details = processed_documents[summary_filename]
        document_id = details["document_id"]

        saved_summary = (
            st.session_state.document_summaries.get(document_id)
        )

        st.caption(
            f"{len(st.session_state.document_summaries)} of "
            f"{document_count} document(s) summarized in this workspace."
        )

        with st.container(border=True):

            show_html(
                document_row_html(
                    summary_filename,
                    details,
                    active_workspace_id,
                    has_summary=bool(saved_summary)
                )
            )

            if st.button(
                (
                    "Regenerate Summary"
                    if saved_summary
                    else "Generate Summary"
                ),
                key=f"summary_{active_workspace_id}_{document_id}",
                type="primary",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        f"Analyzing {summary_filename}..."
                    ):

                        summary = summarize_document(
                            document_id,
                            workspace_id=active_workspace_id
                        )

                        st.session_state.document_summaries[
                            document_id
                        ] = summary

                        save_summaries()

                    st.success(
                        "Document summary generated and saved successfully!"
                    )

                except Exception as error:
                    st.error(
                        f"Summary generation or saving failed: {error}"
                    )

        saved_summary = (
            st.session_state.document_summaries.get(document_id)
        )

        if saved_summary:
            display_summary(saved_summary)

        else:
            empty_state(
                "No summary yet",
                "Generate a summary to see the overview, key points, "
                "important topics and conclusion for this document.",
                icon="sparkle"
            )

    else:
        empty_state(
            "No documents to summarize",
            "Upload and process a document to generate its summary.",
            icon="sparkle"
        )


# ============================================================
# 15. TAB: STRUCTURED INFORMATION EXTRACTION
# ============================================================

with tab_extraction:

    section_header(
        "Structured information extraction",
        "Extract entities, security risks, recommendations and "
        "security controls, supported by source evidence."
    )

    if processed_documents:

        extraction_filename = st.selectbox(
            "Document",
            options=list(processed_documents.keys()),
            key=f"extraction_document_{active_workspace_id}"
        )

        details = processed_documents[extraction_filename]
        document_id = details["document_id"]

        extraction_key = (
            f"{active_workspace_id}_{document_id}"
        )

        with st.container(border=True):

            show_html(
                document_row_html(
                    extraction_filename,
                    details,
                    active_workspace_id,
                    has_extraction=(
                        extraction_key
                        in st.session_state.document_extraction_results
                    )
                )
            )

            if st.button(
                "Extract Document Information",
                key=f"extract_{extraction_key}",
                type="primary",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        f"Analyzing {extraction_filename} and "
                        "extracting information..."
                    ):

                        results = extract_document_information(
                            document_id,
                            workspace_id=active_workspace_id
                        )

                        if not isinstance(results, dict):
                            raise ValueError(
                                "The extraction engine returned an invalid result."
                            )

                        required_categories = [
                            "entities",
                            "risks",
                            "recommendations",
                            "security_controls"
                        ]

                        for category in required_categories:
                            if category not in results:
                                results[category] = []

                        st.session_state.document_extraction_results[
                            extraction_key
                        ] = results

                    st.success(
                        "Structured information extracted successfully!"
                    )

                except Exception as error:
                    st.error(
                        f"Information extraction failed: {error}"
                    )

        saved_results = (
            st.session_state.document_extraction_results.get(
                extraction_key
            )
        )

        if saved_results:
            display_extraction_results(saved_results)

        else:
            empty_state(
                "Nothing extracted yet",
                "Run the extraction to list entities, risks, "
                "recommendations and security controls with page evidence.",
                icon="scan"
            )

    else:
        empty_state(
            "No documents to analyze",
            "Upload and process a document to extract structured "
            "information.",
            icon="scan"
        )


# ============================================================
# 16. TAB: CROSS-DOCUMENT COMPARISON
# ============================================================

with tab_compare:

    section_header(
        "Cross-document intelligence",
        "Compare two documents inside the active workspace."
    )

    if len(processed_documents) >= 2:

        comparison_names = list(processed_documents.keys())

        with st.container(border=True):

            st.markdown("#### Compare two documents")

            compare_col_1, compare_col_2 = st.columns(2)

            with compare_col_1:
                first_filename = st.selectbox(
                    "First document",
                    options=comparison_names,
                    key=f"comparison_document_1_{active_workspace_id}"
                )

            second_options = [
                name
                for name in comparison_names
                if name != first_filename
            ]

            with compare_col_2:
                second_filename = st.selectbox(
                    "Second document",
                    options=second_options,
                    key=f"comparison_document_2_{active_workspace_id}"
                )

            first_document_id = processed_documents[
                first_filename
            ]["document_id"]

            second_document_id = processed_documents[
                second_filename
            ]["document_id"]

            show_html(
                '<div class="id-compare-docs">'
                "<div>"
                '<div class="id-compare-label">Document A</div>'
                + document_row_html(
                    first_filename,
                    processed_documents[first_filename],
                    active_workspace_id
                )
                + "</div><div>"
                '<div class="id-compare-label">Document B</div>'
                + document_row_html(
                    second_filename,
                    processed_documents[second_filename],
                    active_workspace_id
                )
                + "</div></div>"
            )

            comparison_question = st.text_area(
                "What would you like to compare?",
                placeholder=(
                    "Example: Compare the security responsibilities, "
                    "risk management practices, and incident response procedures."
                ),
                height=100,
                key=f"comparison_question_{active_workspace_id}"
            )

            if st.button(
                "Compare Documents",
                type="primary",
                use_container_width=True,
                key="run_document_comparison"
            ):

                try:

                    if len(comparison_question) > MAX_CHAT_QUESTION_CHARS:
                        raise ValueError(
                            "The comparison question must not exceed "
                            f"{MAX_CHAT_QUESTION_CHARS:,} characters."
                        )

                    with st.spinner(
                        "Retrieving evidence and comparing both documents..."
                    ):

                        result = compare_documents(
                            first_document_id,
                            second_document_id,
                            comparison_query=(
                                comparison_question.strip()
                                if comparison_question.strip()
                                else None
                            ),
                            workspace_id=active_workspace_id
                        )

                    st.session_state.comparison_result = result

                    st.session_state.comparison_pair = (
                        active_workspace_id,
                        first_document_id,
                        second_document_id
                    )

                except Exception as error:

                    st.session_state.comparison_result = None

                    st.error(
                        f"Document comparison failed: {error}"
                    )

        current_pair = (
            active_workspace_id,
            first_document_id,
            second_document_id
        )

        if (
            st.session_state.comparison_result
            and st.session_state.comparison_pair == current_pair
        ):
            render_comparison_result(
                st.session_state.comparison_result
            )

        elif st.session_state.comparison_result:
            st.info(
                "The selected workspace or documents have changed. "
                "Run the comparison again."
            )

    else:
        empty_state(
            "Comparison needs two documents",
            "Process at least two documents in this workspace "
            "to use cross-document comparison.",
            icon="compare"
        )


# ============================================================
# 17. FOOTER
# ============================================================

show_html(
    '<div class="id-footer">'
    "<strong>IntelliDocs AI</strong><br>"
    "Intelligent Document Question Answering<br>"
    "Built with Python · Streamlit · ChromaDB · Ollama"
    "</div>"
)