# Hybrid retrieval

The retrieval modules implement BM25, pgvector cosine similarity, score fusion and optional BGE CrossEncoder reranking. Embeddings are obtained from Ollama and must have 1024 dimensions. The generator includes source selection and citation checking. No precomputed embeddings or business records are distributed.

## Setup

1. Create a dedicated PostgreSQL database with pgvector available. Apply `database/init_vector.sql` using psql.
2. Copy `.env.example` to `.env` and set real local credentials. Do not commit `.env`.
3. Install `pip install -r requirements-rag.txt`. Start Ollama and pull `mxbai-embed-large` and `qwen3:8b`.
4. Run `python -m scripts.company_knowledge` to ingest explicitly representative sample documents into a dedicated database, then `python -m scripts.sync_company_knowledge_rag` to embed them.
5. Run `python -m rag.hybrid_search` or `python -m rag.reranker` for interactive retrieval.

The example company is fictional; its capabilities are not verified commercial evidence. External model and database integration has not yet been validated in the public CI.
