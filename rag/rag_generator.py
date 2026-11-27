import os
import re
import json
import requests
import psycopg2

from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "mxbai-embed-large"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "qwen3:8b"
)

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "BAAI/bge-reranker-v2-m3"
)

# mxbai-embed-large dans ton environnement
EMBEDDING_DIMENSION = 1024


# ============================================================
# RETRIEVAL CONFIGURATION
# ============================================================

VECTOR_TOP_K = 15
BM25_TOP_K = 15
HYBRID_TOP_K = 12
RERANK_TOP_K = 10

# Nombre maximum de documents finaux
FINAL_TOP_K = 5

# Hybrid search weights
VECTOR_WEIGHT = 0.60
BM25_WEIGHT = 0.40


# ============================================================
# LLM CONFIGURATION
# ============================================================

LLM_CONTEXT_SIZE = 8192

# Augmenté de 1000 à 1800 pour éviter :
# done_reason = length
LLM_MAX_OUTPUT_TOKENS = 1800

LLM_TEMPERATURE = 0.0

LLM_TIMEOUT = 900

# Qwen3 ne doit pas utiliser son budget pour le thinking
LLM_DISABLE_THINKING = True


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    """
    Create PostgreSQL connection.
    """

    if not DATABASE_URL:
        raise ValueError(
            "DATABASE_URL is missing from .env"
        )

    return psycopg2.connect(
        DATABASE_URL
    )


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clean_text(text):
    if text is None:
        return ""

    text = str(text)

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def parse_metadata(metadata):
    """
    PostgreSQL JSON/JSONB can arrive as dict or string.
    """

    if metadata is None:
        return {}

    if isinstance(metadata, dict):
        return metadata

    if isinstance(metadata, str):

        try:

            value = json.loads(
                metadata
            )

            if isinstance(value, dict):
                return value

        except Exception:
            pass

    return {}


def tokenize(text):
    """
    Tokenizer used by BM25.
    """

    if not text:
        return []

    text = text.lower()

    return re.findall(
        r"[a-zA-Z0-9_+#./-]+",
        text
    )


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

def load_knowledge_chunks():
    """
    Load all knowledge chunks and embeddings
    from PostgreSQL.
    """

    conn = get_connection()

    cursor = conn.cursor()

    query = """
        SELECT
            id,
            document_id,
            document_type,
            title,
            content,
            metadata,
            embedding
        FROM knowledge_chunks
        WHERE embedding IS NOT NULL
        ORDER BY id
    """

    cursor.execute(query)

    rows = cursor.fetchall()

    cursor.close()
    conn.close()

    chunks = []

    for row in rows:

        chunks.append({
            "id": row[0],
            "document_id": row[1],
            "document_type": row[2],
            "title": row[3],
            "content": row[4],
            "metadata": parse_metadata(row[5]),
            "embedding": row[6]
        })

    print(
        f"{len(chunks)} chunks loaded from PostgreSQL"
    )

    return chunks


# ============================================================
# OLLAMA EMBEDDING
# ============================================================

def generate_embedding(text):
    """
    Generate query embedding using Ollama.
    """

    if not text:
        raise ValueError(
            "Cannot generate embedding for empty text."
        )

    url = (
        f"{OLLAMA_BASE_URL}/api/embed"
    )

    payload = {
        "model": EMBEDDING_MODEL,
        "input": text
    }

    response = requests.post(
        url,
        json=payload,
        timeout=300
    )

    response.raise_for_status()

    data = response.json()

    embeddings = data.get(
        "embeddings"
    )

    if not embeddings:

        raise ValueError(
            "Ollama returned no embeddings."
        )

    embedding = embeddings[0]

    if len(embedding) != EMBEDDING_DIMENSION:

        raise ValueError(
            f"Embedding dimension is "
            f"{len(embedding)} but expected "
            f"{EMBEDDING_DIMENSION}."
        )

    return embedding


# ============================================================
# VECTOR SEARCH
# ============================================================

def vector_search(
    query,
    top_k=VECTOR_TOP_K
):
    """
    Semantic search using pgvector cosine similarity.
    """

    query_embedding = generate_embedding(
        query
    )

    vector_string = (
        "["
        +
        ",".join(
            str(value)
            for value in query_embedding
        )
        +
        "]"
    )

    conn = get_connection()

    cursor = conn.cursor()

    sql = """
        SELECT
            id,
            document_id,
            document_type,
            title,
            content,
            metadata,
            1 - (embedding <=> %s::vector)
                AS similarity
        FROM knowledge_chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """

    cursor.execute(
        sql,
        (
            vector_string,
            vector_string,
            top_k
        )
    )

    rows = cursor.fetchall()

    cursor.close()
    conn.close()

    results = []

    for row in rows:

        results.append({

            "id": row[0],

            "document_id": row[1],

            "document_type": row[2],

            "title": row[3],

            "content": row[4],

            "metadata": parse_metadata(
                row[5]
            ),

            "vector_score": safe_float(
                row[6]
            )
        })

    return results


# ============================================================
# BM25 SEARCH
# ============================================================

def bm25_search(
    query,
    chunks,
    top_k=BM25_TOP_K
):
    """
    Lexical retrieval using BM25.
    """

    if not chunks:
        return []

    corpus = [

        tokenize(
            chunk.get(
                "content",
                ""
            )
        )

        for chunk in chunks
    ]

    bm25 = BM25Okapi(
        corpus
    )

    query_tokens = tokenize(
        query
    )

    if not query_tokens:
        return []

    scores = bm25.get_scores(
        query_tokens
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index:
            scores[index],
        reverse=True
    )

    results = []

    for index in ranked_indices[:top_k]:

        result = chunks[index].copy()

        result["bm25_score"] = safe_float(
            scores[index]
        )

        results.append(
            result
        )

    return results


# ============================================================
# SCORE NORMALIZATION
# ============================================================

def min_max_normalize(values):

    if not values:
        return []

    minimum = min(values)

    maximum = max(values)

    if minimum == maximum:

        return [
            1.0
            for _ in values
        ]

    return [

        (
            value - minimum
        )
        /
        (
            maximum - minimum
        )

        for value in values
    ]


# ============================================================
# HYBRID SEARCH
# ============================================================

def hybrid_search(
    query,
    chunks,
    top_k=HYBRID_TOP_K
):
    """
    Hybrid retrieval:

        Vector search = 60%
        BM25          = 40%
    """

    vector_results = vector_search(
        query,
        VECTOR_TOP_K
    )

    bm25_results = bm25_search(
        query,
        chunks,
        BM25_TOP_K
    )

    vector_scores = [

        result["vector_score"]

        for result in vector_results
    ]

    bm25_scores = [

        result["bm25_score"]

        for result in bm25_results
    ]

    normalized_vector = (
        min_max_normalize(
            vector_scores
        )
    )

    normalized_bm25 = (
        min_max_normalize(
            bm25_scores
        )
    )

    combined = {}

    # --------------------------------------------------------
    # VECTOR RESULTS
    # --------------------------------------------------------

    for i, result in enumerate(
        vector_results
    ):

        chunk_id = result["id"]

        item = result.copy()

        item["normalized_vector"] = (
            normalized_vector[i]
        )

        item["normalized_bm25"] = 0.0

        item["bm25_score"] = 0.0

        combined[chunk_id] = item

    # --------------------------------------------------------
    # BM25 RESULTS
    # --------------------------------------------------------

    for i, result in enumerate(
        bm25_results
    ):

        chunk_id = result["id"]

        if chunk_id not in combined:

            item = result.copy()

            item["normalized_vector"] = 0.0

            item["normalized_bm25"] = (
                normalized_bm25[i]
            )

            combined[chunk_id] = item

        else:

            combined[chunk_id][
                "normalized_bm25"
            ] = normalized_bm25[i]

            combined[chunk_id][
                "bm25_score"
            ] = result[
                "bm25_score"
            ]

    # --------------------------------------------------------
    # HYBRID SCORE
    # --------------------------------------------------------

    for result in combined.values():

        vector_score = safe_float(
            result.get(
                "normalized_vector",
                0.0
            )
        )

        bm25_score = safe_float(
            result.get(
                "normalized_bm25",
                0.0
            )
        )

        result["hybrid_score"] = (

            VECTOR_WEIGHT
            * vector_score

            +

            BM25_WEIGHT
            * bm25_score
        )

    ranked = sorted(

        combined.values(),

        key=lambda result:
            result["hybrid_score"],

        reverse=True
    )

    return ranked[:top_k]


# ============================================================
# RERANKER
# ============================================================

def load_reranker():

    print(
        f"Loading reranker: {RERANKER_MODEL}"
    )

    model = CrossEncoder(
        RERANKER_MODEL
    )

    print(
        "Reranker loaded"
    )

    return model


def rerank(
    query,
    candidates,
    reranker,
    top_k=RERANK_TOP_K
):
    """
    CrossEncoder reranking.
    """

    if not candidates:
        return []

    pairs = [

        (
            query,

            clean_text(
                candidate.get(
                    "content",
                    ""
                )
            )
        )

        for candidate in candidates
    ]

    scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )

    results = []

    for candidate, score in zip(
        candidates,
        scores
    ):

        result = candidate.copy()

        result["reranker_score"] = (
            safe_float(score)
        )

        results.append(
            result
        )

    results.sort(

        key=lambda result:
            result["reranker_score"],

        reverse=True
    )

    return results[:top_k]


# ============================================================
# SOURCE HELPERS
# ============================================================

def get_source_id(result):

    return str(
        result.get(
            "document_id",
            "UNKNOWN"
        )
    )


def get_document_type(result):

    value = result.get(
        "document_type"
    )

    if value:

        return str(
            value
        ).lower().strip()

    metadata = parse_metadata(
        result.get(
            "metadata"
        )
    )

    value = metadata.get(
        "document_type"
    )

    if value:

        return str(
            value
        ).lower().strip()

    return "unknown"


def get_display_title(result):
    """
    Get a human-readable title.
    """

    title = result.get(
        "title"
    )

    if title:

        title = clean_text(
            title
        )

        if title:

            return title

    metadata = parse_metadata(
        result.get(
            "metadata"
        )
    )

    for key in [

        "title",
        "document_title",
        "project_name",
        "document_name",
        "name"

    ]:

        value = metadata.get(
            key
        )

        if value:

            value = clean_text(
                value
            )

            if value:

                return value

    content = result.get(
        "content",
        ""
    )

    if content:

        match = re.search(
            r"^\s*#\s+(.+)$",
            content,
            re.MULTILINE
        )

        if match:

            return clean_text(
                match.group(1)
            )

    return get_source_id(
        result
    )


def get_source_key(result):

    return get_source_id(
        result
    )


# ============================================================
# DOCUMENT PRIORITY
# ============================================================

def document_priority(
    document_type
):
    """
    Only used as a tiny tie-breaker.
    """

    priorities = {

        "project": 5,

        "project_document": 5,

        "employee_cv": 4,

        "employee": 4,

        "cv": 4,

        "technology": 2,

        "rfp": 1,

        "unknown": 0
    }

    return priorities.get(
        document_type,
        0
    )


# ============================================================
# SOURCE DIVERSIFICATION
# ============================================================

def diversify_results(
    ranked_results,
    final_top_k=FINAL_TOP_K
):
    """
    Keep only one chunk per document.

    This prevents one project from filling
    the entire context with multiple chunks.
    """

    candidates = []

    for result in ranked_results:

        reranker_score = safe_float(
            result.get(
                "reranker_score",
                0.0
            )
        )

        selection_score = (

            reranker_score

            +

            (
                0.001

                *

                document_priority(
                    get_document_type(
                        result
                    )
                )
            )
        )

        item = result.copy()

        item["selection_score"] = (
            selection_score
        )

        candidates.append(
            item
        )

    candidates.sort(

        key=lambda result:
            result["selection_score"],

        reverse=True
    )

    selected = []

    used_documents = set()

    for result in candidates:

        source_key = get_source_key(
            result
        )

        if source_key in used_documents:
            continue

        selected.append(
            result
        )

        used_documents.add(
            source_key
        )

        if len(selected) >= final_top_k:
            break

    return selected


# ============================================================
# REMOVE REDUNDANT TECHNOLOGY SOURCES
# ============================================================

def remove_redundant_technology_sources(
    results
):
    """
    Remove generic technology documents if there are already
    at least two direct project sources.

    This function is generic and does not depend on specific
    project IDs.
    """

    project_results = [

        result

        for result in results

        if get_document_type(result)
        in {
            "project",
            "project_document"
        }
    ]

    if len(project_results) >= 2:

        filtered = [

            result

            for result in results

            if get_document_type(result)
            != "technology"
        ]

        return filtered

    return results


# ============================================================
# CONTEXT
# ============================================================

def truncate_content(
    content,
    max_chars=5000
):

    content = clean_text(
        content
    )

    if len(content) <= max_chars:

        return content

    return (

        content[:max_chars]

        +

        "\n[CONTENT TRUNCATED]"
    )


def build_context(
    results
):
    """
    Build the evidence context sent to Qwen.
    """

    blocks = []

    for index, result in enumerate(
        results,
        start=1
    ):

        source_id = get_source_id(
            result
        )

        document_type = get_document_type(
            result
        )

        title = get_display_title(
            result
        )

        content = truncate_content(
            result.get(
                "content",
                ""
            ),
            max_chars=5000
        )

        block = f"""
SOURCE {index}
SOURCE_ID: {source_id}
DOCUMENT_TYPE: {document_type}
TITLE: {title}

CONTENT:
{content}

END SOURCE {index}
"""

        blocks.append(
            block
        )

    return "\n".join(
        blocks
    )


# ============================================================
# RAG PROMPT
# ============================================================

def build_rag_prompt(
    query,
    context
):
    """
    Strict grounding prompt.

    The model must only use retrieved evidence.
    """

    return f"""
Tu es un assistant RAG professionnel pour une plateforme
d'analyse d'appels d'offres et d'intelligence commerciale.

Réponds uniquement avec les informations présentes dans le
KNOWLEDGE CONTEXT.

RÈGLES STRICTES :

1. N'invente aucune information.

2. N'utilise pas tes connaissances générales pour compléter
   les données manquantes.

3. Chaque affirmation factuelle importante doit être suivie
   d'une citation.

   FORMAT OBLIGATOIRE :

   [project_013]

   Exemple :
   Le projet utilise FastAPI [project_013].

   N'utilise PAS :
   [SOURCE_ID: project_013]

4. Une source de type PROJECT peut prouver uniquement les
   informations explicitement présentes dans cette source.

5. Une source TECHNOLOGY décrit une technologie.
   Elle ne prouve PAS qu'un projet utilise cette technologie
   sauf si cette utilisation est explicitement documentée.

6. Une source RFP décrit les exigences du client.
   Elle ne prouve PAS qu'Example Company possède déjà cette capacité.

7. Une source EMPLOYEE_CV peut prouver les compétences d'un
   employé, mais ne prouve PAS automatiquement qu'un projet
   utilise ces compétences.

8. Ne combine jamais plusieurs sources pour créer un fait
   qui n'est explicitement présent dans aucune source.

9. N'invente aucun client, projet, technologie, résultat,
   budget, date, chiffre ou performance.

10. Les scores de recherche ne sont pas des preuves.

11. Utilise uniquement les SOURCE_ID présents dans le contexte.

12. Si une information manque, écris exactement :

    Cette information n'est pas suffisamment documentée dans
    la base de connaissances fournie.

13. Les citations doivent utiliser exactement :

    [SOURCE_ID]

    Exemple :
    [project_013]

14. Réponds en français.

15. Ne donne pas une information simplement parce qu'elle
    semble logique ou probable.

FORMAT DE RÉPONSE :

Réponse directe

Éléments documentés

Projets / capacités pertinents

Limites / informations manquantes

Sources

QUESTION :

{query}

KNOWLEDGE CONTEXT :

{context}

Vérifie chaque affirmation avant de répondre.

Retourne uniquement la réponse finale.
"""


# ============================================================
# QWEN GENERATION
# ============================================================

def generate_answer(
    prompt
):
    """
    Generate the final answer using Ollama/Qwen3.
    """

    print(
        f"\nGenerating answer with {LLM_MODEL}..."
    )

    print(
        "LLM configuration:"
    )

    print(
        f"  Context size : {LLM_CONTEXT_SIZE}"
    )

    print(
        f"  Max output   : {LLM_MAX_OUTPUT_TOKENS}"
    )

    print(
        f"  Temperature  : {LLM_TEMPERATURE}"
    )

    print(
        "  Thinking     : disabled"
    )

    # --------------------------------------------------------
    # DISABLE QWEN THINKING
    # --------------------------------------------------------

    if LLM_DISABLE_THINKING:

        final_prompt = (

            "/no_think\n\n"

            +

            prompt
        )

    else:

        final_prompt = prompt

    # --------------------------------------------------------
    # OLLAMA API
    # --------------------------------------------------------

    url = (
        f"{OLLAMA_BASE_URL}/api/generate"
    )

    payload = {

        "model": LLM_MODEL,

        "prompt": final_prompt,

        "stream": False,

        "options": {

            "temperature":
                LLM_TEMPERATURE,

            "num_ctx":
                LLM_CONTEXT_SIZE,

            "num_predict":
                LLM_MAX_OUTPUT_TOKENS
        }
    }

    try:

        response = requests.post(

            url,

            json=payload,

            timeout=LLM_TIMEOUT
        )

        response.raise_for_status()

    except requests.exceptions.Timeout:

        raise RuntimeError(
            "Ollama timed out while generating "
            "the RAG answer."
        )

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"Error communicating with Ollama: {error}"
        )

    data = response.json()

    answer = data.get(
        "response",
        ""
    ).strip()

    done_reason = data.get(
        "done_reason",
        "unknown"
    )

    print(
        f"LLM done reason: {done_reason}"
    )

    if not answer:

        raise RuntimeError(
            "Qwen3 returned an empty answer."
        )

    return answer


# ============================================================
# CITATION EXTRACTION
# ============================================================

def extract_citations(
    answer
):
    """
    Extract valid source IDs from the answer.

    Supports:

        [project_013]

    and backward-compatible:

        [SOURCE_ID: project_013]
    """

    if not answer:

        return []

    citations = []

    # --------------------------------------------------------
    # STANDARD FORMAT
    # [project_013]
    # --------------------------------------------------------

    standard_matches = re.findall(

        r"\[([A-Za-z0-9_-]+)\]",

        answer
    )

    for citation in standard_matches:

        citation = citation.strip()

        if citation not in citations:

            citations.append(
                citation
            )

    # --------------------------------------------------------
    # VERBOSE FORMAT
    # [SOURCE_ID: project_013]
    # --------------------------------------------------------

    verbose_matches = re.findall(

        r"\[SOURCE_ID\s*:\s*([A-Za-z0-9_-]+)\]",

        answer,

        flags=re.IGNORECASE
    )

    for citation in verbose_matches:

        citation = citation.strip()

        if citation not in citations:

            citations.append(
                citation
            )

    return citations


# ============================================================
# CITATION VALIDATION
# ============================================================

def validate_citations(
    answer,
    results
):
    """
    Validate generated citations against the retrieved sources.
    """

    valid_ids = {

        get_source_id(result)

        for result in results
    }

    citations = extract_citations(
        answer
    )

    invalid = [

        citation

        for citation in citations

        if citation not in valid_ids
    ]

    if not citations:

        status = (
            "WARNING_NO_CITATIONS"
        )

    elif invalid:

        status = "INVALID"

    else:

        status = "VALID"

    return {

        "citations_found":
            citations,

        "invalid_citations":
            invalid,

        "all_valid":
            len(invalid) == 0,

        "status":
            status
    }


# ============================================================
# DISPLAY CONTEXT SOURCES
# ============================================================

def print_context_sources(
    results
):

    print(
        "\nContext built from:"
    )

    for result in results:

        print(

            "-",

            get_source_id(
                result
            ),

            "|",

            get_display_title(
                result
            ),

            "| type:",

            get_document_type(
                result
            )
        )


# ============================================================
# DISPLAY STATISTICS
# ============================================================

def print_statistics(
    chunks,
    hybrid_results,
    reranked_results,
    final_results
):

    unique_documents = {

        get_source_id(result)

        for result in final_results
    }

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RETRIEVAL STATISTICS"
    )

    print(
        "=" * 70
    )

    print(
        f"Knowledge chunks:       {len(chunks)}"
    )

    print(
        f"Hybrid candidates:      {len(hybrid_results)}"
    )

    print(
        f"Reranked candidates:    {len(reranked_results)}"
    )

    print(
        f"Final evidence sources: {len(final_results)}"
    )

    print(
        f"Unique documents:       {len(unique_documents)}"
    )


# ============================================================
# DISPLAY SOURCES
# ============================================================

def print_sources(
    results
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        "SOURCES UTILISEES"
    )

    print(
        "=" * 70
    )

    for index, result in enumerate(
        results,
        start=1
    ):

        print(
            f"\n[{index}]"
        )

        print(
            "Document ID:",
            get_source_id(result)
        )

        print(
            "Title:",
            get_display_title(result)
        )

        print(
            "Type:",
            get_document_type(result)
        )

        print(
            "Vector score:",
            round(
                safe_float(
                    result.get(
                        "vector_score"
                    )
                ),
                4
            )
        )

        print(
            "BM25 score:",
            round(
                safe_float(
                    result.get(
                        "bm25_score"
                    )
                ),
                4
            )
        )

        print(
            "Hybrid score:",
            round(
                safe_float(
                    result.get(
                        "hybrid_score"
                    )
                ),
                4
            )
        )

        print(
            "Reranker score:",
            round(
                safe_float(
                    result.get(
                        "reranker_score"
                    )
                ),
                4
            )
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "TENDER INTELLIGENCE - PROFESSIONAL RAG"
    )

    print(
        "=" * 70
    )

    # ========================================================
    # TEST QUERY
    # ========================================================

    query = (
        "Does Example Company have experience with AI-powered "
        "telecom network monitoring using FastAPI, "
        "PostgreSQL, Docker and anomaly detection? "
        "Which relevant capabilities and projects can "
        "be identified?"
    )

    print(
        "\nQUESTION:"
    )

    print(
        query
    )

    # ========================================================
    # LOAD KNOWLEDGE
    # ========================================================

    print(
        "\nLoading knowledge base..."
    )

    chunks = load_knowledge_chunks()

    if not chunks:

        print(
            "ERROR: No knowledge chunks found."
        )

        return

    # ========================================================
    # HYBRID RETRIEVAL
    # ========================================================

    print(
        "\nRunning hybrid retrieval..."
    )

    hybrid_results = hybrid_search(

        query,

        chunks,

        HYBRID_TOP_K
    )

    print(
        f"{len(hybrid_results)} hybrid candidates retrieved"
    )

    # ========================================================
    # RERANKER
    # ========================================================

    reranker = load_reranker()

    print(
        "\nRunning reranking..."
    )

    reranked_results = rerank(

        query,

        hybrid_results,

        reranker,

        RERANK_TOP_K
    )

    print(
        f"{len(reranked_results)} candidates reranked"
    )

    # ========================================================
    # SOURCE DIVERSIFICATION
    # ========================================================

    print(
        "\nApplying source diversification..."
    )

    final_results = diversify_results(

        reranked_results,

        FINAL_TOP_K
    )

    # ========================================================
    # REMOVE REDUNDANT TECHNOLOGIES
    # ========================================================

    final_results = (
        remove_redundant_technology_sources(
            final_results
        )
    )

    print(
        f"{len(final_results)} final evidence sources selected"
    )

    # ========================================================
    # PRINT SOURCES
    # ========================================================

    print_context_sources(
        final_results
    )

    # ========================================================
    # BUILD CONTEXT
    # ========================================================

    context = build_context(
        final_results
    )

    # ========================================================
    # BUILD PROMPT
    # ========================================================

    prompt = build_rag_prompt(

        query,

        context
    )

    # ========================================================
    # GENERATE ANSWER
    # ========================================================

    answer = generate_answer(
        prompt
    )

    # ========================================================
    # VALIDATE CITATIONS
    # ========================================================

    citation_validation = (
        validate_citations(
            answer,
            final_results
        )
    )

    # ========================================================
    # PRINT ANSWER
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RAG ANSWER"
    )

    print(
        "=" * 70
    )

    print(
        answer
    )

    # ========================================================
    # CITATION VALIDATION
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "CITATION VALIDATION"
    )

    print(
        "=" * 70
    )

    print(
        "Citations found:",
        citation_validation[
            "citations_found"
        ]
    )

    print(
        "Status:",
        citation_validation[
            "status"
        ]
    )

    if citation_validation[
        "invalid_citations"
    ]:

        print(
            "Invalid citations:",
            citation_validation[
                "invalid_citations"
            ]
        )

    # ========================================================
    # STATISTICS
    # ========================================================

    print_statistics(

        chunks,

        hybrid_results,

        reranked_results,

        final_results
    )

    # ========================================================
    # SOURCES
    # ========================================================

    print_sources(
        final_results
    )

    # ========================================================
    # END
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RAG PIPELINE FINISHED"
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()