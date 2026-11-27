
import hashlib
import json
import os
from pathlib import Path

import psycopg2
import requests
from dotenv import load_dotenv
from psycopg2 import sql
from psycopg2.extras import Json

load_dotenv()
DATABASE_URL = os.getenv('DATABASE_URL')
OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434').rstrip('/')
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'mxbai-embed-large')
DIM = 1024
SOURCE_TYPE = 'company_knowledge'


def columns(conn, table):
    with conn.cursor() as cur:
        cur.execute('''SELECT column_name, data_type FROM information_schema.columns
                       WHERE table_schema=current_schema() AND table_name=%s''', (table,))
        return dict(cur.fetchall())


def choose(cols, *names):
    return next((n for n in names if n in cols), None)


def get_embedding(text):
    response = requests.post(f'{OLLAMA_BASE_URL}/api/embed',
                             json={'model': EMBEDDING_MODEL, 'input': text}, timeout=180)
    response.raise_for_status()
    embeddings = response.json().get('embeddings')
    if not embeddings or len(embeddings[0]) != DIM:
        raise ValueError('Embedding Ollama absent ou dimension différente de 1024')
    return '[' + ','.join(map(str, embeddings[0])) + ']'


def load_source_rows(conn):
    """Reflect current company tables rather than assume columns from a previous script."""
    doc_cols = columns(conn, 'company_knowledge_documents')
    claim_cols = columns(conn, 'company_knowledge_claims')
    if not doc_cols or not claim_cols:
        raise RuntimeError('Tables company_knowledge_documents / company_knowledge_claims introuvables')
    print('Document columns:', sorted(doc_cols))
    print('Claim columns:', sorted(claim_cols))
    with conn.cursor() as cur:
        cur.execute('SELECT * FROM company_knowledge_documents')
        doc_names = [d[0] for d in cur.description]
        docs = [dict(zip(doc_names, row)) for row in cur.fetchall()]
        cur.execute('SELECT * FROM company_knowledge_claims')
        claim_names = [d[0] for d in cur.description]
        claims = [dict(zip(claim_names, row)) for row in cur.fetchall()]

    # Use full document text if present; fallback to structured claims, never fabricate evidence.
    doc_text_key = choose(doc_cols, 'content', 'raw_text', 'text', 'body', 'markdown_content')
    doc_id_key = choose(doc_cols, 'id', 'document_id')
    doc_title_key = choose(doc_cols, 'title', 'filename', 'name', 'source_file')
    doc_by_id = {str(d[doc_id_key]): d for d in docs} if doc_id_key else {}
    records = []
    if doc_text_key:
        for d in docs:
            content = str(d.get(doc_text_key) or '').strip()
            if not content:
                continue
            source_id = str(d.get(doc_id_key) or d.get(doc_title_key) or 'unknown')
            title = str(d.get(doc_title_key) or source_id)
            records.append(('doc:' + source_id, title, content, {'source_table': 'company_knowledge_documents', 'source_id': source_id}))

    # Claims can be indexed independently; preserve exact source fields in text and metadata.
    claim_id_key = choose(claim_cols, 'id', 'claim_id')
    claim_doc_key = choose(claim_cols, 'document_id', 'source_document_id')
    claim_text_keys = [k for k in ('description', 'statement', 'claim_text', 'content', 'text', 'evidence_text', 'evidence_quote', 'citation', 'title', 'name', 'category', 'claim_type', 'capability_name') if k in claim_cols]
    for i, c in enumerate(claims):
        if not claim_text_keys:
            raise RuntimeError('Aucune colonne textuelle connue dans company_knowledge_claims. Afficher le schéma avant synchronisation.')
        parts = [f'{k}: {c[k]}' for k in claim_text_keys if c.get(k) is not None and str(c[k]).strip()]
        if not parts:
            continue
        source_id = str(c.get(claim_id_key) if claim_id_key else i)
        parent_id = str(c.get(claim_doc_key) or '') if claim_doc_key else ''
        parent = doc_by_id.get(parent_id, {})
        title = str(c.get('title') or c.get('name') or c.get('capability_name') or parent.get(doc_title_key, '') or f'Example Company claim {source_id}')
        records.append(('claim:' + source_id, title, '\n'.join(parts), {'source_table': 'company_knowledge_claims', 'source_id': source_id, 'source_document_id': parent_id}))
    if not records:
        raise RuntimeError('Aucun texte exploitable dans les documents ou claims; rien indexé')
    return records


def sync(conn):
    target_cols = columns(conn, 'knowledge_chunks')
    required = {'document_id', 'document_type', 'title', 'content', 'metadata', 'embedding'}
    if not required.issubset(target_cols):
        raise RuntimeError(f'Colonnes manquantes dans knowledge_chunks: {required - set(target_cols)}')
    records = load_source_rows(conn)
    print(f'Sources indexables: {len(records)}')
    inserted = updated = unchanged = 0
    with conn.cursor() as cur:
        cur.execute('SELECT id, document_id, content, metadata FROM knowledge_chunks WHERE document_type=%s', (SOURCE_TYPE,))
        existing = {}
        for row_id, doc_id, content, metadata in cur.fetchall():
            existing.setdefault(str(doc_id), []).append((row_id, content, metadata or {}))
    for source_id, title, content, meta in records:
        doc_id = 'company:' + source_id
        digest = hashlib.sha256(content.encode('utf-8')).hexdigest()
        meta.update({'source_kind': 'representative_internal', 'content_sha256': digest, 'embedding_model': EMBEDDING_MODEL})
        matches = existing.get(doc_id, [])
        if len(matches) > 1:
            raise RuntimeError(f'Doublons existants pour {doc_id}: intervention manuelle nécessaire')
        if matches and matches[0][1] == content and matches[0][2].get('embedding_model') == EMBEDDING_MODEL:
            unchanged += 1
            print('UNCHANGED', doc_id)
            continue
        vector = get_embedding(content)
        try:
            with conn.cursor() as cur:
                if matches:
                    cur.execute('''UPDATE knowledge_chunks SET title=%s, content=%s, metadata=%s::jsonb,
                                   embedding=%s::vector WHERE id=%s''',
                                (title, content, json.dumps(meta), vector, matches[0][0]))
                    updated += 1
                    print('UPDATED', doc_id)
                else:
                    cur.execute('''INSERT INTO knowledge_chunks
                                   (document_id, document_type, title, content, metadata, embedding)
                                   VALUES (%s,%s,%s,%s,%s::jsonb,%s::vector)''',
                                (doc_id, SOURCE_TYPE, title, content, json.dumps(meta), vector))
                    inserted += 1
                    print('INSERTED', doc_id)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    with conn.cursor() as cur:
        cur.execute('SELECT count(*) FROM knowledge_chunks')
        total = cur.fetchone()[0]
        cur.execute('SELECT count(*) FROM knowledge_chunks WHERE document_type=%s', (SOURCE_TYPE,))
        company = cur.fetchone()[0]
    return {'sources': len(records), 'inserted': inserted, 'updated': updated, 'unchanged': unchanged, 'total_chunks': total, 'company_chunks': company}


def main():
    if not DATABASE_URL:
        raise RuntimeError('DATABASE_URL manquante dans .env')
    with psycopg2.connect(DATABASE_URL) as conn:
        print(json.dumps(sync(conn), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
