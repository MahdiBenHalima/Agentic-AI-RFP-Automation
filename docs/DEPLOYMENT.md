# Local container deployment

Docker Compose runs a shared application volume, one API service, one workflow worker, one research worker, PostgreSQL with pgvector and Ollama. The optional automation profile starts n8n. This is a local development topology, not a hardened production deployment. API and n8n bind to loopback; database and model ports are not published.

1. Copy .env.example to .env. Generate independent URL-safe random passwords and secrets, for example with python -c "import secrets; print(secrets.token_hex(32))". Use the same database password in POSTGRES_PASSWORD and DATABASE_URL. Set RFP_API_TOKEN and, if using n8n, N8N_ENCRYPTION_KEY. Never commit this file.
2. Run docker compose config --quiet, then docker compose up -d --build.
3. Run docker compose exec ollama ollama pull mxbai-embed-large and docker compose exec ollama ollama pull qwen3:8b. Allow sufficient disk space and memory.
4. Run docker compose exec api alembic upgrade head.
5. Run docker compose exec api python -m scripts.company_knowledge, then docker compose exec api python -m scripts.sync_company_knowledge_rag. This indexes representative examples, not verified commercial evidence.
6. Check http://localhost:8000/health. See API.md for authenticated routes. To use the host Python environment instead of Compose, replace the database hostname with localhost and supply an independently running PostgreSQL service.

The default image provides hybrid lexical/vector retrieval and agent services. Optional CrossEncoder and full RAG generator use requirements-rag.txt in a separate host environment or a custom image. Download model weights only from trusted sources. No GPU acceleration is configured.

## n8n

Run docker compose --profile automation up -d n8n. Open http://localhost:5678, create your local account and import the JSON workflows in workflows/n8n. Create an HTTP Header Auth credential with Name Authorization and Value Bearer followed by your local API token. Select it on each HTTP Request node.

The examples accept explicit publication and lot identifiers. They enqueue an inspection or research job and perform one status check after a short wait. A QUEUED or RUNNING response is not a completed job: use the returned run_id with the corresponding GET endpoint to continue polling. They never submit a proposal. They require prepared report inputs; the examples do not automatically collect or analyze a new notice.

## Validation limits

Container images and n8n imports have not yet been executed in a live environment. CI checks syntax, workflow structure and offline application behavior; it does not establish production readiness or model quality.
