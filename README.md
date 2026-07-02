# HR Policy Assistant : Context-Aware Document RAG Agent

A **Retrieval-Augmented Generation (RAG)** application that enables users to ask natural language questions about HR policies and company documents while ensuring every response is grounded strictly in the provided documents.

The application ingests PDF and TXT documents, converts them into vector embeddings using Hugging Face Sentence Transformers, stores them in ChromaDB, retrieves the most relevant document chunks for each query, and generates answers using the Groq LLM.

To reduce hallucinations, the assistant implements retrieval and prompt-level guardrails. If the requested information is not available in the document collection, it responds with:

> **"I don't have enough information to answer that."**

---

# Project Objectives

- Build a Retrieval-Augmented Generation (RAG) system for HR and company policy documents.
- Ingest PDF and TXT documents into a vector database.
- Generate embeddings using Hugging Face Sentence Transformers.
- Retrieve the **Top 3** most relevant document chunks for each user query.
- Generate grounded answers using the Groq LLM.
- Prevent hallucinations using retrieval and prompt-level guardrails.

---

# System Architecture

```text
                    Documents
     ┌─────────────────────────────────┐
     │ employee_handbook.pdf           │
     │ company_policy_manual.pdf       │
     │ faq.txt                         │
     └───────────────┬─────────────────┘
                     │
                     ▼
             Document Ingestion
                     │
                     ▼
                Text Chunking
                     │
                     ▼
          Hugging Face Embeddings
 (sentence-transformers/all-MiniLM-L6-v2)
                     │
                     ▼
                 ChromaDB
                     │
                     ▼
          Semantic Similarity Search
              (Top 3 Retrieval)
                     │
                     ▼
            Retrieval Guardrails
                     │
                     ▼
                  Groq LLM
                     │
                     ▼
          Grounded Answer + Sources
```

---

# Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.11+ |
| API Framework | FastAPI |
| LLM | Groq |
| Framework | LangChain |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| PDF Loader | PyPDFLoader |
| Text Loader | TextLoader |
| Data Validation | Pydantic |
| Retry Logic | Tenacity |
| Logging | Python Logging |

---

# Project Structure

```text
hr-policy-rag-agent/
│
├── app/
│   ├── config.py
│   ├── ingestion.py
│   ├── logging_conf.py
│   ├── main.py
│   ├── rag_chain.py
│   └── schemas.py
│
├── chroma_db/
│
├── documents/
│   ├── employee_handbook.pdf
│   ├── company_policy_manual.pdf
│   └── faq.txt
│
├── tests/
│
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

---

# Installation

Clone the repository.

```bash
git clone https://github.com/<your-github-username>/hr-policy-rag-agent.git
```

Navigate to the project directory.

```bash
cd hr-policy-rag-agent
```

Create a virtual environment.

```bash
python -m venv .venv
```

Activate the virtual environment.

**Windows**

```bash
.venv\Scripts\activate
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install the required dependencies.

```bash
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
LLM_TEMPERATURE=0.1
LLM_MAX_TOKENS=500
LLM_MAX_RETRIES=3

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

CHROMA_PERSIST_DIR=./chroma_db
COLLECTION_NAME=documents

CHUNK_SIZE=800
CHUNK_OVERLAP=150

TOP_K=3
MAX_DISTANCE_THRESHOLD=0.8
LOG_LEVEL=INFO

DOCUMENTS_DIR=./documents
```

---

# Running the Application

Start the FastAPI application.

```bash
uvicorn app.main:app --reload
```

Open the interactive API documentation.

```text
http://127.0.0.1:8000/docs
```

---

# Ingest the Documents

Place your documents inside the `documents/` directory.

```text
documents/
├── employee_handbook.pdf
├── company_policy_manual.pdf
└── faq.txt
```

Run the ingestion endpoint.

```http
POST /ingest
```

The ingestion pipeline will:

- Load all supported documents.
- Split documents into chunks.
- Generate embeddings.
- Store embeddings in ChromaDB.

---

# Query the Knowledge Base

Use the query endpoint.

```http
POST /query
```

Example request:

```json
{
    "question": "Can employees work remotely?"
}
```

Example response:

```json
{
    "answer": "Employees can work remotely, but only after receiving approval from their department manager. Once approved, they are required to maintain reliable internet, attend scheduled meetings, meet assigned deadlines, and remain available during working hours.",
    "sources": [
        {
            "document": "employee_handbook.pdf",
            "page": 1,
            "score": 0.3506,
            "excerpt": "Employees may work remotely only after receiving approval from their department manager..."
        }
    ],
    "grounded": true
}
```

For questions outside the available documents, the assistant returns:

```text
I don't have enough information to answer that.
```

---

# Future Improvements

- Hybrid Search (Vector + Keyword Search)
- Cross-Encoder Reranking
- OCR support for scanned PDFs
- Conversation Memory
- Metadata Filtering
- Streaming Responses
- Docker Support
- CI/CD Pipeline
- Cloud Deployment (AWS, Azure, or GCP)
- React or Streamlit Frontend

---

# License

This project is provided for educational and demonstration purposes.

---

# Author

**Sherif Okemakinde**

AI Engineer | Data Scientist | Machine Learning Engineer

GitHub: https://github.com/cheryvmak/hr-policy-rag-agent
