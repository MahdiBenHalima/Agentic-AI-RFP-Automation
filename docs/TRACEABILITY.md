# Feature traceability

| Capability | Implementation |
|---|---|
| TED acquisition | collectors/ted_collector.py, collectors/ted_mapper.py |
| Qualification | preprocessing/ |
| Document intelligence | document_processing/ |
| Requirement extraction | scripts/rfp_analysis_v4.py |
| Knowledge indexing | scripts/company_knowledge.py, scripts/sync_company_knowledge_rag.py |
| Hybrid retrieval | rag/hybrid_search.py, rag/vector_search.py |
| Optional reranking and generation | rag/reranker.py, rag/rag_generator.py |
| Matching and audit | scripts/capability_matching_agent.py, scripts/audit_capability_matching.py |
| Decision gates | scripts/go_no_go_agent.py |
| Draft generation | scripts/proposal_generation_agent.py, scripts/proposal_generation_langgraph.py |
| Report orchestration | scripts/rfp_orchestrator.py |
| Tool calling | scripts/rfp_tool_calling.py |
| API and queues | scripts/rfp_api.py, scripts/rfp_research_api.py |
| Workers | scripts/rfp_worker.py, scripts/rfp_research_worker.py |
| Automation | workflows/n8n/, compose.yaml |

Offline tests establish regression behavior, not live model quality. The public edition separates upstream acquisition and extraction from report orchestration and requires human review.
