# TicketIQ — AI-Powered IT Helpdesk Triage & Grounded Resolution Engine

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://supabase.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Orchestrator-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Gemini](https://img.shields.io/badge/Gemini_1.5_Flash-Google_AI-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**TicketIQ** is a production-grade, AI-powered IT helpdesk system that unifies **explainable machine learning classification**, **sub-100ms vector similarity search**, and **grounded Retrieval-Augmented Generation (RAG)** to slash Mean Time To Resolve (MTTR) for enterprise support desks.

---

## 📌 Problem Statement

Enterprise IT support teams face three major operational bottlenecks:
1. **Manual Triage Latency & Inconsistency**: Incoming tickets sit in queues unassigned for hours; priority and category assignments vary widely across different support agents.
2. **Knowledge Silos & Reinventing the Wheel**: Up to 40% of incoming IT issues are duplicates or near-duplicates of previously resolved incidents, yet agents spend hours re-diagnosing known bugs.
3. **LLM Hallucinations in Automated Support**: Generic generative chatbots make up troubleshooting commands or cite non-existent internal knowledge bases when asked to solve complex IT faults.

---

## 🚀 Core Features

- **⚡ Sub-25ms Explainable Auto-Triage**: Dual Scikit-Learn multiclass classifiers trained on dense sentence embeddings (`all-MiniLM-L6-v2`) predict ticket **Category** (*Hardware, Software, Network, Access*) and **Priority** (*Low, Medium, High, Critical*) with calibrated probability distributions.
- **🔍 Sub-100ms Vector Similarity Retrieval**: Supabase PostgreSQL with the `pgvector` extension and HNSW indexing calculates cosine similarity against historical resolved tickets, providing support agents with instant relevant past fixes (Hit@3 benchmark $\ge 80\%$).
- **🛡️ Grounded RAG Incident Resolution**: LangChain RAG pipeline powered by **Google Gemini 1.5 Flash** generates deterministic, structured resolution steps constrained strictly to retrieved context—preventing hallucinations.
- **📊 Living Interview & Architecture Documentation**: Built with end-to-end mathematical rigor and system design documentation for every trade-off (TF-IDF vs Embeddings, HNSW vs IVFFlat, Cosine vs Euclidean metrics).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Client Tier
        UI["Flutter Web Agent Dashboard"]
        Swagger["Swagger UI / Automated Pytest Suite"]
    end

    subgraph Application Tier [FastAPI Backend]
        Auth["OAuth2 & JWT Auth / RBAC"]
        Router["FastAPI Router (/api/v1/tickets)"]
        
        subgraph ML & RAG Services
            TriageSvc["Triage Classifier Service\n(all-MiniLM-L6-v2 + Logistic Regression)"]
            EmbedSvc["Embedding Service\n(sentence-transformers: 384-dim)"]
            RAGSvc["Grounded RAG Engine\n(LangChain + Gemini 1.5 Flash)"]
        end
    end

    subgraph Data Tier [Supabase PostgreSQL + pgvector]
        UsersTbl[("users table\n(RBAC & Auth)")]
        TicketsTbl[("tickets table\n(B-Tree + HNSW Vector Index)")]
    end

    subgraph External Hosted API
        Gemini["Google Gemini 1.5 Flash API\n(Google AI Studio)"]
    end

    UI -->|HTTPS / JWT Bearer| Router
    Swagger -->|HTTPS / JWT Bearer| Router
    Router --> Auth
    Router --> TriageSvc
    Router --> EmbedSvc
    Router --> RAGSvc
    
    TriageSvc -->|Loads serialized .joblib| EmbedSvc
    EmbedSvc -->|Generates 384-dim vector| TicketsTbl
    RAGSvc -->|Top-3 vector similarity query <=>| TicketsTbl
    RAGSvc -->|Formatted prompt with context| Gemini
    Gemini -->|Structured JSON fix| RAGSvc

    Router -->|SQLAlchemy ORM| UsersTbl
    Router -->|SQLAlchemy ORM| TicketsTbl
```

---

## 🛠️ Production Tech Stack

| Component | Technology | Rationale & Architectural Defense |
| :--- | :--- | :--- |
| **Backend Framework** | **FastAPI (Python 3.11)** | High-throughput async ASGI framework, native Pydantic validation, automatic OpenAPI generation. |
| **ML Triage Classifier** | **Scikit-Learn + Sentence-Transformers** | Lightweight inference ($<25\text{ ms}$, $<300\text{ MB}$ RAM), explainable calibrated probabilities, zero cold-start delay compared to giant LLM fine-tunes. |
| **Embeddings** | **`all-MiniLM-L6-v2`** | 384-dimensional dense vectors balancing semantic resolution, fast CPU encoding, and low vector storage overhead. |
| **Database & Vector Store** | **PostgreSQL + `pgvector` (Supabase)** | Eliminates dual-database drift by co-locating relational ticket metadata and vector embeddings in a single ACID-compliant PostgreSQL database with HNSW indexing. |
| **RAG Orchestrator** | **LangChain** | Manages prompt templates, structured Pydantic output parsers, and retrieval chains. |
| **LLM Provider** | **Google Gemini 1.5 Flash** | Sub-second inference latency, generous free tier via Google AI Studio, highly capable structured JSON generation. |
| **Frontend Dashboard** | **Flutter Web** | Cross-platform, reactive support agent queue and one-click resolution UI. |

---

## 🗺️ 5-Phase Implementation Roadmap

- [x] **Phase 1: Standalone Classifier & ML Pipeline**
  - [x] Exploratory Data Analysis scaffold (`ml/notebooks/01_eda_and_baseline.ipynb`)
  - [x] Text cleaning, stratified 80/20 Train/Test split & validation (`ml/preprocess.py`)
  - [x] Baseline & embedding-backed Logistic Regression trainer (`ml/train.py`, `ml/predict.py`)
  - [x] Automated ML unit & end-to-end tests (`ml/tests/test_ml_pipeline.py`)
- [x] **Phase 2: Vector Search & pgvector Setup**
  - [x] PostgreSQL + `pgvector` schema with HNSW `vector_cosine_ops` index (`backend/db/schema.sql`)
  - [x] 384-dim unit-normalized embedder (`ml/embedder.py`) & resolved-ticket ingestion (`scripts/ingest_historical_tickets.py`)
  - [x] Hit@3 retrieval evaluator (`ml/evaluate_retrieval.py`) & retrieval tests (`ml/tests/test_phase2_retrieval.py`)
- [x] **Phase 3: Grounded RAG Chain & Authenticated FastAPI Backend (Core MVP)**
  - [x] FastAPI application factory with JWT authentication and RBAC (`user`, `agent`, `admin`)
  - [x] Alembic database migration (`backend/alembic/versions/001_initial_schema.py`)
  - [x] Ticket ingestion, auto-triage, similarity search & grounded RAG endpoints (`/api/v1/tickets`, `/api/v1/ml/*`)
  - [x] Automated Pytest suite covering Auth, CRUD, ML inference, and mocked RAG chains (`backend/tests/`)
- [x] **Phase 4: Flutter Web Agent Dashboard**
  - [x] Responsive support agent queue with status filters and AI triage badges (`frontend/ticketiq_dashboard/`)
  - [x] Similar resolved tickets view, grounded RAG generation, and 1-click resolution update
  - [x] Static analysis (`flutter analyze`), widget tests (`test/widget_test.dart`), and web release bundle
- [x] **Phase 5: Containerization, CI & Deployment Config**
  - [x] Multi-stage `Dockerfile`, `.dockerignore`, `docker-compose.yml` (`pgvector/pgvector:pg16` + API), and `render.yaml`
  - [x] GitHub Actions CI running ML/FastAPI Pytest, Alembic migration check, and Flutter tests (`.github/workflows/ci.yml`)
  - [ ] Live cloud deployment smoke test against hosted Render & Supabase credentials

---

## 📁 Repository Structure

```text
TicketIQ/
├── .github/workflows/ci.yml    # Automated Python + Flutter CI checks
├── backend/
│   ├── alembic/                # Database migrations
│   ├── app/                    # FastAPI app, ORM models, schemas, ML/RAG services
│   ├── db/schema.sql           # PostgreSQL + pgvector HNSW DDL
│   └── tests/                  # FastAPI & RAG Pytest suite
├── docs/                       # Architectural specs, interview journal, HTML/PDFs
├── frontend/
│   └── ticketiq_dashboard/     # Flutter Web agent dashboard & widget tests
├── ml/
│   ├── data/                   # Dataset schema & raw data instructions
│   ├── notebooks/              # EDA & experimentation notebooks
│   ├── tests/                  # Phase 1 & 2 ML/retrieval Pytest suite
│   ├── embedder.py             # Shared 384-dim unit vector encoder
│   ├── evaluate_retrieval.py   # Hit@3 benchmark evaluator
│   ├── predict.py              # CLI & shared inference scorer
│   ├── preprocess.py           # Text normalization & CSV validation
│   └── train.py                # TF-IDF & embedding Logistic Regression trainer
├── scripts/
│   ├── build_docs_and_pdfs.py  # Automated PDF & HTML documentation generator
│   └── ingest_historical_tickets.py
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/Ad895731/ticketiq.git
cd ticketiq
```

### 2. Run Backend & ML Tests Locally
```bash
cp .env.example .env
pip install -r backend/requirements.txt
PYTHONPATH=. pytest -v ml/tests backend/tests
uvicorn backend.app.main:app --reload --port 8000
```

### 3. Run the Flutter Web Dashboard
```bash
cd frontend/ticketiq_dashboard
flutter pub get
flutter test
flutter run -d chrome --dart-define=API_BASE_URL=http://localhost:8000
```

### 4. Run Full Stack with Docker Compose (`pgvector` + API)
```bash
docker compose up --build
```

### 5. Review Documentation & Architectural Blueprints
Open the interactive documentation reader locally in your browser:
```bash
open docs/index.html
```

---

## 📄 License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
