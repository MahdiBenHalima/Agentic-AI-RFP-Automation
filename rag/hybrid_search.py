import os
import requests
import psycopg2

from dotenv import load_dotenv
from rank_bm25 import BM25Okapi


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

OLLAMA_EMBED_URL = f"{OLLAMA_BASE_URL}/api/embed"

TOP_K_VECTOR = 10
TOP_K_BM25 = 10
TOP_K_FINAL = 5


# ============================================================
# TOKENIZATION BM25
# ============================================================

def tokenize(text):

    return text.lower().split()


# ============================================================
# GENERER L'EMBEDDING
# ============================================================

def generate_query_embedding(query):

    response = requests.post(
        OLLAMA_EMBED_URL,
        json={
            "model": EMBEDDING_MODEL,
            "input": query
        },
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    embeddings = data.get("embeddings")

    if not embeddings:
        raise ValueError(
            "Ollama n'a retourné aucun embedding."
        )

    embedding = embeddings[0]

    if len(embedding) != 1024:
        raise ValueError(
            f"Dimension incorrecte : "
            f"{len(embedding)}. "
            f"Attendu : 1024."
        )

    return embedding


# ============================================================
# RECUPERER LES CHUNKS
# ============================================================

def load_chunks(connection):

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            id,
            document_id,
            document_type,
            title,
            content,
            metadata
        FROM knowledge_chunks
        WHERE embedding IS NOT NULL
        ORDER BY id;
        """
    )

    rows = cursor.fetchall()

    cursor.close()

    return rows


# ============================================================
# RECHERCHE VECTORIELLE
# ============================================================

def vector_search(
    connection,
    query_embedding,
    top_k
):

    embedding_string = (
        "["
        +
        ",".join(
            str(value)
            for value in query_embedding
        )
        +
        "]"
    )

    cursor = connection.cursor()

    cursor.execute(
        """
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
        LIMIT %s;
        """,
        (
            embedding_string,
            embedding_string,
            top_k
        )
    )

    results = cursor.fetchall()

    cursor.close()

    return results


# ============================================================
# RECHERCHE BM25
# ============================================================

def bm25_search(
    chunks,
    query,
    top_k
):

    documents = [
        tokenize(row[4])
        for row in chunks
    ]

    bm25 = BM25Okapi(documents)

    query_tokens = tokenize(query)

    scores = bm25.get_scores(
        query_tokens
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices[:top_k]:

        row = chunks[index]

        results.append(
            {
                "id": row[0],
                "document_id": row[1],
                "document_type": row[2],
                "title": row[3],
                "content": row[4],
                "metadata": row[5],
                "bm25_score": float(
                    scores[index]
                )
            }
        )

    return results


# ============================================================
# NORMALISATION DES SCORES
# ============================================================

def normalize_scores(results, score_key):

    if not results:
        return results

    scores = [
        result[score_key]
        for result in results
    ]

    min_score = min(scores)
    max_score = max(scores)

    # Tous les scores sont identiques
    if max_score == min_score:

        for result in results:
            result[f"{score_key}_normalized"] = 1.0

        return results

    for result in results:

        result[f"{score_key}_normalized"] = (
            (
                result[score_key] - min_score
            )
            /
            (
                max_score - min_score
            )
        )

    return results


# ============================================================
# FUSION DES RESULTATS
# ============================================================

def hybrid_fusion(
    vector_results,
    bm25_results,
    top_k
):

    combined = {}

    # --------------------------------------------------------
    # Résultats vectoriels
    # --------------------------------------------------------

    for row in vector_results:

        (
            chunk_id,
            document_id,
            document_type,
            title,
            content,
            metadata,
            similarity
        ) = row

        combined[chunk_id] = {

            "id": chunk_id,

            "document_id": document_id,

            "document_type": document_type,

            "title": title,

            "content": content,

            "metadata": metadata,

            "vector_score": float(
                similarity
            ),

            "bm25_score": 0.0
        }

    # --------------------------------------------------------
    # Résultats BM25
    # --------------------------------------------------------

    for result in bm25_results:

        chunk_id = result["id"]

        if chunk_id not in combined:

            combined[chunk_id] = {

                "id": chunk_id,

                "document_id":
                    result["document_id"],

                "document_type":
                    result["document_type"],

                "title":
                    result["title"],

                "content":
                    result["content"],

                "metadata":
                    result["metadata"],

                "vector_score": 0.0,

                "bm25_score":
                    result["bm25_score"]
            }

        else:

            combined[chunk_id][
                "bm25_score"
            ] = result["bm25_score"]

    # --------------------------------------------------------
    # Normalisation
    # --------------------------------------------------------

    results = list(
        combined.values()
    )

    # Vector
    normalize_scores(
        results,
        "vector_score"
    )

    # BM25
    normalize_scores(
        results,
        "bm25_score"
    )

    # --------------------------------------------------------
    # Score hybride
    # --------------------------------------------------------
    #
    # 60% semantic
    # 40% lexical
    #
    # Ces poids pourront être ajustés
    # après les tests.
    #

    for result in results:

        result["hybrid_score"] = (

            0.60
            *
            result[
                "vector_score_normalized"
            ]

            +

            0.40
            *
            result[
                "bm25_score_normalized"
            ]
        )

    # --------------------------------------------------------
    # Tri final
    # --------------------------------------------------------

    results.sort(
        key=lambda x:
            x["hybrid_score"],
        reverse=True
    )

    return results[:top_k]


# ============================================================
# AFFICHAGE
# ============================================================

def display_results(
    results
):

    print()
    print("=" * 70)
    print("RESULTATS HYBRID SEARCH")
    print("=" * 70)

    if not results:

        print(
            "Aucun résultat trouvé."
        )

        return

    for rank, result in enumerate(
        results,
        start=1
    ):

        print()
        print(
            f"#{rank} "
            f"{result['document_id']}"
        )

        print(
            f"Type           : "
            f"{result['document_type']}"
        )

        print(
            f"Titre          : "
            f"{result['title']}"
        )

        print(
            f"Vector score   : "
            f"{result['vector_score']:.4f}"
        )

        print(
            f"BM25 score     : "
            f"{result['bm25_score']:.4f}"
        )

        print(
            f"Hybrid score   : "
            f"{result['hybrid_score']:.4f}"
        )

        print(
            f"Chunk ID       : "
            f"{result['id']}"
        )

        print()
        print("Contenu :")

        print(
            result["content"][:500]
        )

        print("-" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("TENDER INTELLIGENCE - HYBRID SEARCH")
    print("=" * 70)

    query = (
        "AI powered telecom network monitoring "
        "with anomaly detection and real-time alerts "
        "using FastAPI PostgreSQL Docker"
    )

    print()
    print(
        f"Query : {query}"
    )

    # --------------------------------------------------------
    # Connexion
    # --------------------------------------------------------

    print()
    print(
        "Connexion à PostgreSQL..."
    )

    connection = psycopg2.connect(
        DATABASE_URL
    )

    print(
        "Connexion réussie."
    )

    try:

        # ----------------------------------------------------
        # Embedding
        # ----------------------------------------------------

        print()
        print(
            "Génération embedding..."
        )

        query_embedding = (
            generate_query_embedding(
                query
            )
        )

        print(
            "Embedding : "
            f"{len(query_embedding)} dimensions"
        )

        # ----------------------------------------------------
        # Charger les chunks
        # ----------------------------------------------------

        print()
        print(
            "Chargement des chunks..."
        )

        chunks = load_chunks(
            connection
        )

        print(
            f"Chunks chargés : "
            f"{len(chunks)}"
        )

        # ----------------------------------------------------
        # VECTOR SEARCH
        # ----------------------------------------------------

        print()
        print(
            "Recherche vectorielle..."
        )

        vector_results = vector_search(
            connection,
            query_embedding,
            TOP_K_VECTOR
        )

        print(
            f"Résultats vectoriels : "
            f"{len(vector_results)}"
        )

        # ----------------------------------------------------
        # BM25
        # ----------------------------------------------------

        print()
        print(
            "Recherche BM25..."
        )

        bm25_results = bm25_search(
            chunks,
            query,
            TOP_K_BM25
        )

        print(
            f"Résultats BM25 : "
            f"{len(bm25_results)}"
        )

        # ----------------------------------------------------
        # FUSION
        # ----------------------------------------------------

        print()
        print(
            "Fusion des résultats..."
        )

        final_results = hybrid_fusion(
            vector_results,
            bm25_results,
            TOP_K_FINAL
        )

        # ----------------------------------------------------
        # AFFICHAGE
        # ----------------------------------------------------

        display_results(
            final_results
        )

    finally:

        connection.close()

        print()
        print(
            "Connexion PostgreSQL fermée."
        )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    main()