
# IntelliDocs AI

### An AI-Powered Document Intelligence Platform Using Retrieval-Augmented Generation (RAG)

IntelliDocs AI is an intelligent document analysis platform that enables users to upload, organize, search, analyze, compare, and interact with documents using Large Language Models (LLMs).

Built with Python, Streamlit, ChromaDB, Sentence Transformers, and Ollama, the platform combines semantic search, BM25 keyword retrieval, and Reciprocal Rank Fusion to retrieve relevant document information and generate context-aware answers.

The application uses locally hosted LLM inference to provide document-grounded responses with supporting source references.

---

## Key Features

### 1. Intelligent Document Question Answering
- Ask natural-language questions about uploaded documents.
- Generate context-aware answers using retrieved document evidence.
- Display supporting document sources and page references.

### 2. Hybrid Retrieval System
- Semantic search using Sentence Transformers.
- BM25 keyword-based retrieval.
- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- Duplicate-aware retrieval and result filtering.
- Workspace-specific document retrieval.

### 3. Document Management
- Upload PDF and DOCX documents.
- Extract and process document content.
- Organize documents into separate workspaces.
- Delete documents and manage indexed content.
- Detect duplicate documents to reduce redundant indexing.

### 4. Document Intelligence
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
- Integration with Ollama.
- Qwen2.5 1.5B language model.
- Local model inference without depending on a hosted LLM API for generation.

### 7. Containerized Deployment
- Docker-based application packaging.
- Docker Compose configuration.
- Persistent application data.
- Integration with Ollama running on the host machine.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Large Language Model | Qwen2.5 1.5B |
| LLM Runtime | Ollama |
| Vector Database | ChromaDB |
| Embedding Framework | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Retrieval Techniques | Semantic Search, BM25 |
| Ranking | Reciprocal Rank Fusion |
| Document Processing | PyPDF, python-docx |
| Database | SQLite |
| Containerization | Docker, Docker Compose |

---

## System Architecture

```text
                    USER
                     |
                     v
              STREAMLIT UI
                     |
          DOCUMENT MANAGEMENT
                     |
                     v
            DOCUMENT PROCESSING
                     |
              PDF / DOCX LOADER
                     |
                     v
                TEXT CHUNKING
                     |
                     v
            EMBEDDING GENERATION
                     |
                     v
                 CHROMADB
                     |
                     v
              HYBRID RETRIEVAL
                /          \
               /            \
      SEMANTIC SEARCH     BM25 SEARCH
               \            /
                \          /
                     |
                     v
          RECIPROCAL RANK FUSION
                     |
                     v
             RELEVANT EVIDENCE
                     |
                     v
                OLLAMA
                     |
                     v
              QWEN2.5 1.5B
                     |
                     v
           ANSWER GENERATION
                     |
                     v
           ANSWER + SOURCES
                     |
                     v
                    USER
```

---

## Retrieval-Augmented Generation Pipeline

IntelliDocs AI follows a hybrid Retrieval-Augmented Generation architecture.

1. **Document Upload:** Users upload PDF or DOCX files.
2. **Text Extraction:** Document content is extracted and organized.
3. **Chunking:** Extracted content is divided into smaller text segments.
4. **Embedding Generation:** Sentence Transformers convert text chunks into vector embeddings.
5. **Vector Storage:** Chunks, embeddings, and metadata are stored in ChromaDB.
6. **Query Processing:** User questions are processed for document retrieval.
7. **Hybrid Retrieval:** Semantic search and BM25 retrieve relevant content.
8. **Result Fusion:** Reciprocal Rank Fusion combines the retrieval rankings.
9. **Context Preparation:** Relevant evidence is selected and prepared for the language model.
10. **Answer Generation:** Qwen2.5 generates a response using the retrieved context.
11. **Source Attribution:** Supporting document references are returned alongside the answer.

---

## Supported Document Formats

- PDF
- DOCX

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
│   ├── chroma_db/
│   ├── uploads/
│   └── summaries/
│
├── docs/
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

Install the following:

- Python 3.12
- Docker Desktop
- Ollama
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/sehaspk/intellidocs-ai.git

cd intellidocs-ai
```

### 2. Install Ollama

Install Ollama from:

https://ollama.com/

Download the required model:

```bash
ollama pull qwen2.5:1.5b
```

Ensure Ollama is running before using the application.

---

## Running with Docker

Docker is the recommended way to run IntelliDocs AI.

### Build and Start

```bash
docker compose up --build
```

### Access the Application

Open:

http://localhost:8501

### Run in Background

```bash
docker compose up -d
```

### Stop the Application

```bash
docker compose down
```

### View Container Logs

```bash
docker compose logs -f
```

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

Make sure Ollama is running and the Qwen2.5 model is available.

---

## Engineering Highlights

- Hybrid information retrieval combining semantic and keyword search.
- Reciprocal Rank Fusion for ranking retrieved results.
- Persistent vector storage using ChromaDB.
- Workspace-aware document indexing and retrieval.
- Duplicate document detection and duplicate-aware retrieval.
- Evidence-grounded answer generation.
- Source attribution and document-level references.
- Conversation history using SQLite.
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

**GitHub:** [sehaspk](https://github.com/sehaspk)

**Repository:** [IntelliDocs AI](https://github.com/sehaspk/intellidocs-ai)

---

*IntelliDocs AI — Bringing intelligent document understanding and retrieval into a unified AI-powered workspace.*
