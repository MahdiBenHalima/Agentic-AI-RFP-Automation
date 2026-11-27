
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import DateTime, ForeignKey, String, Text, create_engine, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "company_knowledge" / "sources"
REPORT_DIR = ROOT / "data" / "company_knowledge" / "reports"


class Base(DeclarativeBase):
    pass


class KnowledgeDocument(Base):
    __tablename__ = "company_knowledge_documents"
    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    claims: Mapped[list[KnowledgeClaim]] = relationship(back_populates="document", cascade="all, delete-orphan")


class KnowledgeClaim(Base):
    __tablename__ = "company_knowledge_claims"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("company_knowledge_documents.id", ondelete="CASCADE"), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    keywords: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    evidence_quote: Mapped[str] = mapped_column(Text, nullable=False)
    provenance: Mapped[str] = mapped_column(String(32), nullable=False)
    document: Mapped[KnowledgeDocument] = relationship(back_populates="claims")


class ClaimInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    category: Literal["SKILL", "SERVICE", "PROJECT", "CERTIFICATION", "RESOURCE"]
    name: str = Field(min_length=2, max_length=300)
    description: str = Field(min_length=8)
    keywords: list[str] = Field(default_factory=list)
    evidence_quote: str = Field(min_length=8)


class DocumentInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    document_id: str = Field(pattern=r"^[A-Za-z0-9_-]{3,128}$")
    title: str = Field(min_length=3, max_length=300)
    source_kind: Literal["REPRESENTATIVE", "VERIFIED_INTERNAL"] = "REPRESENTATIVE"
    content: str = Field(min_length=20)
    claims: list[ClaimInput] = Field(min_length=1)

    @model_validator(mode="after")
    def verify_evidence(self):
        normalized_content = " ".join(self.content.split())
        for claim in self.claims:
            if " ".join(claim.evidence_quote.split()) not in normalized_content:
                raise ValueError(f"Citation absente du document: {claim.name}")
        return self


def sample_documents() -> list[dict]:
    """Representative data only; never assert as verified Example Company facts."""
    return [
        {
            "document_id": "DEMO-CAP-001", "title": "Catalogue de services — profil représentatif",
            "source_kind": "REPRESENTATIVE",
            "content": """# Catalogue de services Example Company (profil représentatif)
Le catalogue inclut le développement d'applications web et d'API REST avec Python FastAPI, Java Spring Boot et Angular.
L'équipe propose des prestations d'intégration cloud et de déploiement de conteneurs Docker.
Le catalogue inclut des prestations d'audit de sécurité applicative et de tests d'intrusion web.
Une offre de conseil en gouvernance de la sécurité de l'information est décrite.
Aucune capacité SOC 24/7 n'est documentée dans ce catalogue.
""",
            "claims": [
                {"category": "SERVICE", "name": "Développement d'API et applications", "description": "Développement web et API REST avec FastAPI, Spring Boot et Angular.", "keywords": ["fastapi", "spring boot", "angular", "api rest"], "evidence_quote": "Le catalogue inclut le développement d'applications web et d'API REST avec Python FastAPI, Java Spring Boot et Angular."},
                {"category": "SKILL", "name": "Cloud et conteneurs", "description": "Intégration cloud et déploiement de conteneurs Docker.", "keywords": ["cloud", "docker", "conteneurs"], "evidence_quote": "L'équipe propose des prestations d'intégration cloud et de déploiement de conteneurs Docker."},
                {"category": "SERVICE", "name": "Audit de sécurité applicative", "description": "Audit de sécurité applicative et tests d'intrusion web.", "keywords": ["pentest", "ethical hacking", "sécurité applicative"], "evidence_quote": "Le catalogue inclut des prestations d'audit de sécurité applicative et de tests d'intrusion web."},
                {"category": "SERVICE", "name": "Gouvernance SSI", "description": "Conseil en gouvernance de la sécurité de l'information.", "keywords": ["ssi", "gouvernance", "sécurité de l'information"], "evidence_quote": "Une offre de conseil en gouvernance de la sécurité de l'information est décrite."},
            ],
        },
        {
            "document_id": "DEMO-REF-001", "title": "Références de projets — profil représentatif",
            "source_kind": "REPRESENTATIVE",
            "content": """# Références de projets Example Company (profil représentatif)
Projet DEMO-01 : réalisation d'une plateforme de gestion documentaire et d'un moteur de recherche pour une organisation fictive.
Projet DEMO-02 : développement d'une application de suivi d'incidents avec API REST et base de données PostgreSQL pour un client fictif.
Ces références sont des données internes représentatives et ne constituent pas des réalisations commerciales vérifiées.
""",
            "claims": [
                {"category": "PROJECT", "name": "DEMO-01 Gestion documentaire", "description": "Plateforme de gestion documentaire et moteur de recherche, projet représentatif.", "keywords": ["documents", "recherche", "gestion documentaire"], "evidence_quote": "Projet DEMO-01 : réalisation d'une plateforme de gestion documentaire et d'un moteur de recherche pour une organisation fictive."},
                {"category": "PROJECT", "name": "DEMO-02 Suivi d'incidents", "description": "Application de suivi d'incidents avec API REST et PostgreSQL, projet représentatif.", "keywords": ["incidents", "api rest", "postgresql"], "evidence_quote": "Projet DEMO-02 : développement d'une application de suivi d'incidents avec API REST et base de données PostgreSQL pour un client fictif."},
            ],
        },
    ]


def ensure_sources() -> list[Path]:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    if not list(SOURCE_DIR.glob("*.json")):
        for item in sample_documents():
            path = SOURCE_DIR / f"{item['document_id']}.json"
            path.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
    return sorted(SOURCE_DIR.glob("*.json"))


def claim_id(document_id: str, claim: ClaimInput) -> str:
    key = f"{document_id}|{claim.category}|{claim.name.casefold()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def ingest(session: Session, paths: list[Path]) -> dict:
    count_claims = 0
    ids = set()
    for path in paths:
        item = DocumentInput.model_validate_json(path.read_text(encoding="utf-8"))
        if item.document_id in ids:
            raise ValueError(f"Document ID dupliqué: {item.document_id}")
        ids.add(item.document_id)
        content_hash = hashlib.sha256(item.content.encode("utf-8")).hexdigest()
        doc = session.get(KnowledgeDocument, item.document_id)
        if doc is None:
            doc = KnowledgeDocument(id=item.document_id)
            session.add(doc)
        doc.title = item.title
        doc.source_path = str(path.relative_to(ROOT))
        doc.source_kind = item.source_kind
        doc.sha256 = content_hash
        doc.content = item.content
        doc.updated_at = datetime.now(timezone.utc)
        session.flush()
        # Replace only claims belonging to this document: reruns are idempotent.
        for existing in list(session.scalars(select(KnowledgeClaim).where(KnowledgeClaim.document_id == item.document_id))):
            session.delete(existing)
        session.flush()
        for claim in item.claims:
            session.add(KnowledgeClaim(
                id=claim_id(item.document_id, claim), document_id=item.document_id,
                category=claim.category, name=claim.name, description=claim.description,
                keywords=claim.keywords, evidence_quote=claim.evidence_quote,
                provenance=item.source_kind,
            ))
            count_claims += 1
    session.commit()
    return {"documents_ingested": len(paths), "claims_ingested": count_claims}


def main():
    load_dotenv(ROOT / ".env")
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL absent de .env : configurer la base PostgreSQL existante.")
    if not db_url.startswith(("postgresql://", "postgresql+psycopg://", "postgresql+psycopg2://")):
        raise RuntimeError("Cette étape exige PostgreSQL (DATABASE_URL).")
    paths = ensure_sources()
    engine = create_engine(db_url, pool_pre_ping=True)
    # Creates ONLY the two company knowledge tables, leaving existing tables untouched.
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        result = ingest(session, paths)
        records = list(session.scalars(select(KnowledgeClaim).order_by(KnowledgeClaim.category, KnowledgeClaim.name)))
        result["claims"] = [{"id": c.id, "document_id": c.document_id, "category": c.category, "name": c.name, "description": c.description, "keywords": c.keywords, "evidence_quote": c.evidence_quote, "provenance": c.provenance} for c in records]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / "company_knowledge_report.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"documents_ingested": result["documents_ingested"], "claims_ingested": result["claims_ingested"], "claims_in_database": len(result["claims"]), "report": str(output)}, ensure_ascii=False, indent=2))
    engine.dispose()


if __name__ == "__main__":
    main()
