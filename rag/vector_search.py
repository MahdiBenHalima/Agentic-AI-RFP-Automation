import os
import requests
import psycopg2

from dotenv import load_dotenv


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

TOP_K = 5


# ============================================================
# GENERER L'EMBEDDING DE LA REQUETE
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
# RECHERCHE VECTORIELLE
# ============================================================

def vector_search(query, top_k=TOP_K):

    print()
    print("=" * 60)
    print("RECHERCHE VECTORIELLE")
    print("=" * 60)

    print(f"Requête : {query}")
    print()

    # --------------------------------------------------------
    # 1. Transformer la requête en vecteur
    # --------------------------------------------------------

    print("Génération de l'embedding...")

    query_embedding = generate_query_embedding(
        query
    )

    print(
        f"Embedding généré : "
        f"{len(query_embedding)} dimensions"
    )

    # --------------------------------------------------------
    # 2. Transformer le vecteur en format pgvector
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 3. Connexion PostgreSQL
    # --------------------------------------------------------

    print("Connexion à PostgreSQL...")

    connection = psycopg2.connect(
        DATABASE_URL
    )

    print("Connexion réussie.")

    cursor = connection.cursor()

    # --------------------------------------------------------
    # 4. Recherche par similarité cosinus
    # --------------------------------------------------------
    #
    # <=> = distance cosinus dans pgvector
    #
    # Plus la distance est petite,
    # plus le document est similaire.
    #
    # 1 - distance = score de similarité approximatif
    #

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

    # --------------------------------------------------------
    # 5. Affichage
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print(f"TOP {top_k} RESULTATS")
    print("=" * 60)

    if not results:

        print("Aucun résultat trouvé.")

    else:

        for rank, result in enumerate(
            results,
            start=1
        ):

            (
                chunk_id,
                document_id,
                document_type,
                title,
                content,
                metadata,
                similarity
            ) = result

            print()
            print(
                f"#{rank}"
            )

            print(
                f"Document ID : {document_id}"
            )

            print(
                f"Type        : {document_type}"
            )

            print(
                f"Titre       : {title}"
            )

            print(
                f"Similarity  : {similarity:.4f}"
            )

            print(
                f"Chunk ID    : {chunk_id}"
            )

            print(
                "Contenu :"
            )

            print(
                content[:500]
            )

            print("-" * 60)

    cursor.close()

    connection.close()

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 60)
    print("TENDER INTELLIGENCE - VECTOR SEARCH")
    print("=" * 60)

    # --------------------------------------------------------
    # Requête de test
    # --------------------------------------------------------

    query = (
        "AI powered telecom network monitoring "
        "with anomaly detection and real-time alerts"
    )

    vector_search(
        query=query,
        top_k=5
    )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    main()