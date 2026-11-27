# API and background workers

Install `requirements-agents.txt`; for reranking also install `requirements-rag.txt`. Set `RFP_API_TOKEN` in the process environment (random secret, at least 24 characters). Never commit the token. Start `uvicorn scripts.rfp_api:app --host 127.0.0.1 --port 8000`, `python -m scripts.rfp_worker`, and `python -m scripts.rfp_research_worker` in separate terminals with the same environment and project root. Use one worker of each type per root. SQLite stores local job state; PostgreSQL/pgvector stores searchable knowledge. Ollama is required for live research. Review OpenAPI at `/docs` if enabled, and use `Authorization: Bearer YOUR_LOCAL_TOKEN` for protected routes.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Liveness |
| GET | /ready | Readiness |
| GET | /tenders/{publication}/summary | Evidence inventory |
| GET | /tenders/{publication}/reports/{kind} | Allowlisted reports |
| GET | /tenders/{publication}/requirements | Extracted requirements |
| GET | /tenders/{publication}/decisions | Decision reports |
| GET | /tenders/{publication}/proposals/{lot} | Internal draft |
| POST | /workflows | Queue workflow |
| GET | /workflows/{run_id} | Poll workflow |
| POST | /research | Queue tool-enabled research |
| GET | /research/{run_id} | Poll research |

No endpoint submits a commercial proposal. Local-development architecture; do not expose directly to untrusted networks. External services and production deployment are not yet validated.
