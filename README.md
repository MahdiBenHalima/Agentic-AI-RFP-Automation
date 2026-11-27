# Agentic AI for Intelligent RFP Analysis & Workflow Automation

[![CI](https://github.com/MahdiBenHalima/Agentic-AI-RFP-Automation/actions/workflows/ci.yml/badge.svg)](https://github.com/MahdiBenHalima/Agentic-AI-RFP-Automation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-006B64)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![n8n](https://img.shields.io/badge/n8n-Workflow_Automation-EA4B71?logo=n8n&logoColor=white)

**An evidence-driven multi-agent AI system for public procurement intelligence, requirement analysis, capability matching, risk assessment and technical proposal drafting.**

**Author:** Mahdi Ben Halima | Academic engineering project | ENET’Com — Cloud Computing

[Architecture](#system-architecture) · [AI agents](#multi-agent-ai-engine) · [Hybrid RAG](#hybrid-retrieval-augmented-generation) · [Tool calling](#tool-enabled-research-agent) · [Quick start](#quick-start) · [Validation](#testing-and-validation)

## Overview

Public procurement analysis involves searching large volumes of notices, interpreting heterogeneous documents, extracting contractual and technical requirements, assessing organizational capabilities and coordinating proposal preparation. This project brings those tasks together in a modular Python system combining deterministic document processing, local LLMs, specialized LangGraph workflows, hybrid retrieval and asynchronous REST services.

The system is designed to support human decision-making rather than autonomously approve or submit commercial bids. Its core design principle is **evidence before claims**: preserve source references, distinguish missing evidence from proven inability, and block unsupported final decisions.

This public portfolio edition contains functional source modules, automated tests, deployment configuration and representative examples. It does not distribute operational company records, private procurement documents, credentials or precomputed confidential embeddings.

## Engineering highlights

| Area | Implementation |
|---|---|
| Tender intelligence | TED Search API v3, pagination, retry handling, multilingual metadata mapping |
| Document intelligence | XML/eForms parsing, PDF text blocks, page provenance, contextual chunking |
| Qualification | Content hashing, fuzzy deduplication, deadline and business-rule filters |
| Agentic AI | Specialized state graphs, structured LLM outputs, evidence checks and decision gates |
| Hybrid RAG | BM25, Ollama embeddings, PostgreSQL/pgvector cosine similarity, score fusion |
| Advanced retrieval | Optional BGE CrossEncoder reranking, source diversification and citation validation |
| Decision support | Requirement coverage, evidence review, risk and business constraints, Go/No-Go |
| Proposal drafting | Evidence-bound plans, JSON/Markdown/DOCX/PDF outputs and mandatory review |
| Tool calling | LangChain model tool binding, LangGraph ToolNode, bounded read-only tools and traces |
| Backend | FastAPI, Pydantic, authenticated routes, persistent SQLite job queues and workers |
| Automation | Docker Compose topology and importable n8n HTTP workflows |
| Quality | Pytest regression tests and GitHub Actions |

## System architecture

The diagram describes the logical system. Acquisition, RFP extraction and capability analysis are separate entry points; the current workflow orchestrator consumes their prepared reports rather than automatically starting every upstream stage.

```mermaid
flowchart TD
    A["TED Search API / authorized documents"] --> B["Collection and normalization"]
    B --> C["Deduplication and qualification"]
    C --> D["eForms / XML / PDF processing"]
    D --> E["RFP Analysis Agent"]
    K["Representative capability documents"] --> I["Knowledge ingestion"]
    I --> V["Ollama embeddings + PostgreSQL / pgvector"]
    V --> H["Hybrid RAG: BM25 + vector retrieval"]
    H --> X["Optional CrossEncoder / RAG generation"]
    H --> M["Capability Matching Agent"]
    E --> M
    M --> Q["Evidence Audit Agent"]
    Q --> G["Risk assessment / Go-No-Go"]
    E --> O["LangGraph report orchestrator"]
    G --> O
    O --> P["Evidence-bound proposal draft"]
    P --> U["Mandatory human review"]
    N["n8n"] --> F["FastAPI"]
    F --> J["Persistent job queues"]
    J --> W["Workflow worker"]
    W --> O
    J --> R["Research worker"]
    R --> T["LLM + ToolNode"]
    T --> H
    T --> E
    T --> G
```

## 1. Tender acquisition and qualification

The TED collector uses the European public procurement search API, with explicit query parameters, bounded pagination and retry handling for transient network/server errors. The mapper normalizes multilingual titles, buyer details, publication identifiers and country codes into typed Pydantic records.

Qualification combines exact source identifiers, SHA-256 hashes of normalized text and fuzzy title/organization comparisons using RapidFuzz. Configurable filters evaluate geography, relevance keywords, budget and submission deadlines; triage and opportunity gates distinguish relevant technical notices, contract awards and records requiring additional review. A notice title is not treated as proof that a tender is still open.

## 2. Document intelligence and evidence provenance

- Secure XML parsing with defusedxml, extracting eForms lot identifiers, CPV codes, document links and submission deadlines.
- PDF parsing with PyMuPDF, including page numbers, text blocks, bounding boxes, SHA-256 fingerprints and size/page limits.
- Text-quality checks identify pages that may require OCR; OCR execution itself is not included.
- Contextual chunks preserve document, page and block identifiers. Large source blocks are retained when needed for citation fidelity.
- RFP analysis validates extracted evidence against source text, deduplicates requirements and retains multiple citations.

## Multi-agent AI engine

The system uses LangGraph StateGraph workflows and local Ollama chat models. Specialized agents combine model reasoning with deterministic validation rather than relying on unconstrained text generation.

| Component | Technical responsibility |
|---|---|
| RFP Analysis V4 | Chunk inventory, structured requirement extraction, exact citation checks, stable hashes, checkpoints and coverage reporting |
| Capability Matching | Retrieve company-side evidence through hybrid search, classify match/partial match/not demonstrated/unknown, reject unsupported evidence IDs |
| Evidence Audit | Examine supporting claims, identify contradictions and flag uncertain conclusions |
| Go/No-Go | Evaluate mandatory requirements, verified evidence, schedule, resources, financial and approval constraints; conservative decision gates |
| Proposal Generation | Select lot-specific evidence, build plans, draft sections, audit citations and export internal documents |
| Report Orchestrator | Inventory upstream reports, optionally refresh decision gates, generate per-lot drafts, reuse valid checkpoints and reject stale inputs |

### Decision semantics

A missing capability record does not prove that an organization lacks the capability. A retrieval similarity score does not establish compliance. Full document traversal does not establish complete or legally correct requirement extraction. The decision engine therefore separates demonstrated facts, unresolved conditions and human approval.

Proposal drafts remain marked `INTERNAL_DRAFT_NOT_FOR_SUBMISSION`. The API and orchestration do not authorize commercial submission.

The current matching CLI supports requirement-level analysis and a separate lot-title scope diagnostic. The report orchestrator currently expects the lot-scope diagnostic and its audited report; it does not replace a complete requirement-level assessment.

## Hybrid retrieval-augmented generation

```mermaid
flowchart LR
    Q["Query"] --> B["BM25 lexical retrieval"]
    Q --> E["Ollama query embedding"]
    E --> V["pgvector cosine search"]
    B --> F["Normalize and fuse"]
    V --> F
    F --> R["Optional BGE CrossEncoder"]
    R --> S["Selected evidence"]
    S --> L["LLM + citation checks"]
    F --> M["Capability matching / tools"]
```

| Layer | Technology |
|---|---|
| Embedding model | mxbai-embed-large via Ollama, 1,024 dimensions |
| Vector store | PostgreSQL with pgvector |
| Semantic similarity | Cosine distance/similarity |
| Lexical retrieval | rank-bm25 / BM25Okapi |
| Hybrid ranking | Normalized 60% vector and 40% lexical scores in the hybrid search module |
| Optional reranker | BAAI/bge-reranker-v2-m3 using Sentence Transformers CrossEncoder |
| Generation | Local LLM, selected context and citation checking |

The separate RAG generator also implements source prioritization, diversification and redundancy reduction. The matching agent uses the hybrid search path without CrossEncoder reranking. The knowledge ingestion module validates representative claims against their source documents; indexing retains provenance metadata.

See [RAG setup](docs/RAG.md).

## Tool-enabled research agent

The research agent uses LangChain `bind_tools()` and LangGraph `ToolNode` to select and execute bounded read-only business tools, then returns a contextual answer and tool trace.

| Tool | Purpose |
|---|---|
| get_tender_overview | Inspect the RFP report and coverage |
| list_rfp_requirements | Retrieve extracted requirements |
| search_company_knowledge | Search indexed capability evidence |
| get_go_no_go_decision | Read the decision report |
| get_matching_audit | Read the matching evidence audit |

The agent validates publication and lot identifiers, limits tool calls and rounds, and fails closed on execution errors. It is not given arbitrary filesystem or commercial submission tools.

## Backend and workflow automation

FastAPI separates request handling from potentially long-running AI work. SQLite persists job state; dedicated workflow and research workers execute bounded subprocess jobs. PostgreSQL stores tender records and vectorized knowledge. Protected routes use a bearer token, and the queue enforces a configurable pending-job limit.

```mermaid
flowchart LR
    N["n8n / API client"] --> A["FastAPI"]
    A --> J["SQLite queues"]
    J --> W["Workflow worker"]
    J --> R["Research worker"]
    W --> L["LangGraph orchestrator"]
    R --> T["Tool calling"]
    T --> P["PostgreSQL / pgvector"]
    T --> O["Ollama"]
    L --> D["Internal reports and drafts"]
```

| Method | Endpoint |
|---|---|
| GET | /health |
| GET | /ready |
| GET | /tenders/{publication}/summary |
| GET | /tenders/{publication}/reports/{kind} |
| GET | /tenders/{publication}/requirements |
| GET | /tenders/{publication}/decisions |
| GET | /tenders/{publication}/proposals/{lot} |
| POST | /workflows |
| GET | /workflows/{run_id} |
| POST | /research |
| GET | /research/{run_id} |

Two n8n workflow templates demonstrate authenticated job creation and a subsequent status check. They do not contain credentials or automatically submit bids. Jobs that remain queued or running require subsequent polling.

See [API reference](docs/API.md) and [deployment guide](docs/DEPLOYMENT.md).

## Technology stack

| Domain | Stack |
|---|---|
| AI engineering | Python, LangChain, LangGraph, Ollama, Qwen3 |
| Retrieval | BM25, embeddings, pgvector, Sentence Transformers |
| Data | PostgreSQL, SQLAlchemy, Alembic, SQLite |
| Document processing | PyMuPDF, defusedxml, Pydantic, RapidFuzz |
| Services | FastAPI, Uvicorn, HTTPX, Requests |
| Automation | Docker, Docker Compose, n8n |
| Quality | Pytest, GitHub Actions, Git |

## Repository structure

```text
Agentic-AI-RFP-Automation/
├── collectors/             # TED search and metadata mapping
├── preprocessing/          # Deduplication, filtering, triage
├── document_processing/    # XML, eForms, PDF, chunks and quality
├── schemas/                # Typed domain records
├── database/               # ORM, migrations and vector schema
├── rag/                    # Retrieval, reranking and generation
├── scripts/                # Agent workflows and service entry points
│   ├── rfp_analysis_v4.py
│   ├── company_knowledge.py
│   ├── sync_company_knowledge_rag.py
│   ├── capability_matching_agent.py
│   ├── audit_capability_matching.py
│   ├── go_no_go_agent.py
│   ├── proposal_generation_agent.py
│   ├── proposal_generation_langgraph.py
│   ├── rfp_orchestrator.py
│   ├── rfp_tool_calling.py
│   ├── rfp_api.py
│   ├── rfp_worker.py
│   ├── rfp_research_api.py
│   └── rfp_research_worker.py
├── workflows/n8n/          # Automation templates
├── tests/                  # Regression and safety tests
├── docs/                   # Technical guides
├── .github/workflows/      # Continuous integration
├── Dockerfile
├── compose.yaml
└── requirements*.txt
```

## Quick start

### 1. Run the offline test suite

No TED credentials, PostgreSQL server or Ollama model is required for the offline regression suite.

```bash
git clone https://github.com/MahdiBenHalima/Agentic-AI-RFP-Automation.git
cd Agentic-AI-RFP-Automation
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-agents.txt
python -m pytest tests -q
```

### 2. Explore tender collection

The following performs a real network request to TED; adjust the query to your use case and current API syntax.

```python
from collectors.ted_collector import TEDCollector
from collectors.ted_mapper import map_ted_notice
from preprocessing.deduplication import deduplicate_tenders
from preprocessing.ted_triage import triage_ted_notice

notices = TEDCollector().collect(
    query="publication-date>=20261101",
    max_pages=1,
    page_size=10,
)
tenders, duplicates = deduplicate_tenders(
    [map_ted_notice(notice) for notice in notices]
)
for tender in tenders:
    print(triage_ted_notice(tender).model_dump())
```

### 3. Configure the local AI stack

Copy .env.example to .env. Replace the database password, URL and API token with your own values. Use a random token of at least 24 characters.

```bash
docker compose config --quiet
docker compose up -d --build
docker compose exec ollama ollama pull mxbai-embed-large
docker compose exec ollama ollama pull qwen3:8b
docker compose exec api alembic upgrade head
docker compose exec api python -m scripts.company_knowledge
docker compose exec api python -m scripts.sync_company_knowledge_rag
```

For the optional CrossEncoder and full RAG generator, install `requirements-rag.txt` in a configured host environment. The default container image does not install these heavier optional dependencies.

### 4. Analyze an authorized tender

Prepare page/block JSON using PDFDocumentParser and place it in the runtime directory `data/processed_documents/<publication>/`. Replace the example publication and lot identifiers with your own. This is a staged workflow; upstream reports must be generated before report orchestration.

```bash
python -m scripts.rfp_analysis_v4 --publication 123456-2099 --lots LOT-0001
python -m scripts.capability_matching_agent --publication 123456-2099
python -m scripts.capability_matching_agent --publication 123456-2099 --scope-only --lot-title "LOT-0001=Software development"
python -m scripts.audit_capability_matching --publication 123456-2099 --scope-only
python -m scripts.go_no_go_agent --publication 123456-2099 --init-inputs
```

Review and complete the generated business-input template with verified evidence before running the decision engine. Missing evidence must remain unresolved; do not fabricate approval.

```bash
python -m scripts.go_no_go_agent --publication 123456-2099 --no-llm
python -m scripts.rfp_orchestrator --publication 123456-2099 --lots LOT-0001 --inspect-only
python -m scripts.rfp_orchestrator --publication 123456-2099 --lots LOT-0001 --format json
```

To run these CLI commands inside the Compose environment, prefix them with `docker compose exec api`. Ensure the authorized input files are available in the shared application data volume.

### 5. API and n8n

Start the optional automation profile:

```bash
docker compose --profile automation up -d n8n
```

Import the workflows under `workflows/n8n/` and configure HTTP Header Auth with your local bearer token. Use `GET /health` at localhost:8000 to check API liveness. Consult the deployment guide for service configuration and job monitoring.

## Testing and validation

The GitHub Actions workflow installs the agent dependencies and runs the offline pytest suite on Python 3.11. Tests cover tender normalization, deduplication, eForms/PDF parsing, requirement chunking, decision safety gates, proposal citation rules, checkpoints, API authentication, persistent queues, tool-call validation and deployment asset structure.

At documentation time, five consecutive CI runs had completed successfully. The live status badge above reflects subsequent runs.

| Validation area | Evidence / limitation |
|---|---|
| Offline software regression | GitHub Actions |
| LangGraph deterministic paths | Automated tests |
| API and workers | Local fixtures and mocked subprocess boundaries |
| Live TED / Ollama / PostgreSQL integration | Requires environment-specific execution |
| CrossEncoder and model quality | Requires separate evaluation |
| Docker and n8n runtime | Configuration supplied; live execution not yet verified |
| Commercial/legal decision accuracy | Not established by software tests |

No accuracy, latency or production-scale performance metric is claimed without a reproducible evaluation. Tests do not establish semantic correctness or legal compliance.

## Security, traceability and responsible use

- Use authorized input documents and independently verified evidence.
- Runtime data, environment files, local databases and sensitive document formats are excluded from version control by default.
- Public examples are representative, not verified commercial references.
- Source fingerprints, citations, job IDs and tool traces support inspection.
- Keep services local unless independently hardened; configure authentication, secrets and network controls before deployment.
- Final proposals and decisions require qualified human review.

## Engineering contributions

The project demonstrates practical skills in building AI workflows beyond a single conversational interface: integrating official procurement APIs, implementing document intelligence and hybrid retrieval, designing typed agent state graphs and tool-enabled research, enforcing evidence-based decision gates, building asynchronous APIs, and packaging service integrations for repeatable development.

## Roadmap

- Unified acquisition-to-analysis entry point and reproducible synthetic end-to-end demo.
- Live integration checks for PostgreSQL, Ollama, Docker and n8n.
- Quantitative retrieval and requirement extraction evaluation.
- Improved requirement-level aggregation into lot-level decision reports.
- Production observability and deployment hardening.

---

**Mahdi Ben Halima — AI Engineering · Agentic AI · RAG · Cloud Computing**

Academic engineering portfolio. [GitHub profile](https://github.com/MahdiBenHalima)
