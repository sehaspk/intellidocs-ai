# IntelliDocs AI

### AI-Powered Document Intelligence Platform | Retrieval-Augmented Generation (RAG)

IntelliDocs AI is an AI-powered document intelligence platform that enables users to upload, organize, search, analyze, compare, and interact with PDF and DOCX documents through natural-language conversations.

Built using **Python, Streamlit, ChromaDB, Sentence Transformers, and Ollama**, it combines semantic search, BM25 keyword retrieval, and Reciprocal Rank Fusion (RRF) to retrieve relevant document evidence and generate context-aware answers.

The platform uses locally hosted LLM inference with **Qwen2.5 1.5B**, returning document-grounded responses with supporting source references.

---

## Application Preview

### Overview Dashboard
![IntelliDocs AI Overview](docs/images/overview.png)

### Document Management
![Document Management](docs/images/documents.png)

### AI Document Chat
![AI Document Chat](docs/images/ai-chat.png)

---

## Key Features

### 1. Intelligent Document Question Answering
- Ask natural-language questions about uploaded documents.
- Generate context-aware answers using retrieved document evidence.
- Display supporting document sources and page references.
- Maintain conversation history for continued interactions.

### 2. Hybrid Retrieval Engine
- Semantic search using Sentence Transformers.
- BM25 keyword-based retrieval.
- Reciprocal Rank Fusion for combining retrieval rankings.
- Duplicate-aware retrieval and result filtering.
- Workspace-specific document retrieval.

### 3. Document Management
- Upload and process PDF and DOCX documents.
- Organize documents into separate workspaces.
- Delete documents and manage indexed content.
- Detect duplicate documents to prevent redundant indexing.

### 4. Advanced Document Intelligence
- AI-powered document summarization.
- Structured information extraction.
- Document comparison.
- Similarity analysis and evidence mapping.

### 5. Workspace and Conversation Management
- Create and manage multiple workspaces.
- Maintain separate document collections.
- Save conversation history.
- Continue previous conversations.
- Organize document-related interactions.

### 6. Local AI Inference
- Ollama integration.
- Qwen2.5 1.5B language model.
- Local model inference without relying on a hosted LLM API for generation.

### 7. Containerized Deployment
- Docker-based application packaging.
- Docker Compose configuration.
- Persistent application data.
- Integration with Ollama running on the host machine.

---

## System Architecture

The platform follows a hybrid Retrieval-Augmented Generation architecture.

```mermaid
flowchart TD
    A[User] --> B[Streamlit Application]
    B --> C[Document Upload and Management]
    C --> D[PDF / DOCX Processing]
    D --> E[Text Extraction and Chunking]
    E --> F[Embedding Generation]
    F --> G[(ChromaDB Vector Store)]

    H[User Question] --> I[Query Processing]
    I --> J[Hybrid Retrieval]

    G --> J
    J --> K[Semantic Search]
    J --> L[BM25 Keyword Search]

    K --> M[Reciprocal Rank Fusion]
    L --> M

    M --> N[Relevant Evidence Selection]
    N --> O[Ollama]
    O --> P[Qwen2.5 1.5B]
    P --> Q[Grounded Answer Generation]
    Q --> R[Answer with Source References]
    R --> B
```

---

## RAG Pipeline

1. **Document Upload:** Users upload PDF or DOCX files.
2. **Text Extraction:** Document content is extracted and organized.
3. **Text Chunking:** Extracted content is divided into smaller text segments.
4. **Embedding Generation:** Sentence Transformers convert text chunks into vector embeddings.
5. **Vector Storage:** Embeddings, document chunks, and metadata are stored in ChromaDB.
6. **Query Processing:** User questions are processed for document retrieval.
7. **Hybrid Retrieval:** Semantic search and BM25 retrieve relevant content.
8. **Result Fusion:** Reciprocal Rank Fusion combines retrieval rankings.
9. **Evidence Selection:** Relevant document evidence is selected and prepared.
10. **Answer Generation:** Qwen2.5 generates a response using retrieved context.
11. **Source Attribution:** Supporting document references are returned alongside the answer.

---

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.12 |
| Frontend | Streamlit |
| Large Language Model | Qwen2.5 1.5B |
| LLM Runtime | Ollama |
| Vector Database | ChromaDB |
| Embedding Framework | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Retrieval | Semantic Search, BM25 |
| Ranking | Reciprocal Rank Fusion |
| Document Processing | PyPDF, python-docx |
| Application Database | SQLite |
| Containerization | Docker, Docker Compose |

---

## Project Structure

```text
intellidocs-ai/
│
├── app/
│   └── app.py
│
├── backend/
│   ├── document_loader.py
│   ├── chat_history.py
│   └── workspace_manager.py
│
├── rag/
│   ├── embedding_generator.py
│   ├── text_splitter.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── responsibility_scope.py
│   ├── answer_generator.py
│   ├── summarizer.py
│   ├── information_extractor.py
│   └── document_comparator.py
│
├── data/
│   └── .gitkeep
│
├── docs/
│   └── images/
│       ├── overview.png
│       ├── overview1.png
│       ├── documents.png
│       └── ai-chat.png
│
├── reports/
├── tests/
│
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Docker Desktop
- Ollama

### 1. Clone the Repository

```bash
git clone https://github.com/sehaspk/intellidocs-ai.git

cd intellidocs-ai
```

### 2. Install Ollama

Download Ollama:

https://ollama.com/

Pull the required language model:

```bash
ollama pull qwen2.5:1.5b
```

Ensure Ollama is running before starting the application.

---

## Running with Docker

Docker Compose is the recommended way to run IntelliDocs AI.

### 1. Build and Start

```bash
docker compose up --build
```

### 2. Access the Application

Open:

http://localhost:8501

### 3. Run in the Background

```bash
docker compose up -d
```

### 4. Stop the Application

```bash
docker compose down
```

### 5. View Container Logs

```bash
docker compose logs -f
```

**Note:** Ollama runs on the host machine, while the IntelliDocs AI application runs inside Docker. The container connects to the host Ollama service through `host.docker.internal`.

Application data is persisted using a Docker bind mount:

```yaml
volumes:
  - ./data:/app/data
```

This preserves ChromaDB, uploaded documents, summaries, and application databases outside the container.

---

## Running Locally

### 1. Create a Virtual Environment

```bash
python -m venv venv
```

### 2. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the Application

```bash
python -m streamlit run app/app.py
```

Open:

http://localhost:8501

Ensure Ollama is running and the Qwen2.5 model is available.

---

## Engineering Highlights

- Hybrid information retrieval combining semantic and keyword search.
- Reciprocal Rank Fusion for combining retrieval rankings.
- Persistent vector storage using ChromaDB.
- Workspace-aware document indexing and retrieval.
- Duplicate document detection and duplicate-aware retrieval.
- Evidence-grounded answer generation.
- Source attribution and document-level references.
- Conversation history management using SQLite.
- Local LLM inference through Ollama.
- Containerized deployment using Docker Compose.

---

## Future Improvements

- Cloud deployment and scalable infrastructure.
- User authentication and role-based access control.
- Automated CI/CD pipeline.
- Advanced retrieval evaluation and optimization.
- Additional document format support.
- Improved multi-user document management.

---

## Developer

**GitHub Profile:**  
https://github.com/sehaspk

**Project Repository:**  
https://github.com/sehaspk/intellidocs-ai

---

*IntelliDocs AI — Bringing intelligent document understanding and retrieval into a unified AI-powered workspace.*