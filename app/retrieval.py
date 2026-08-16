import logging
import os

import psycopg
from dotenv import load_dotenv

from app.embeddings import embed_texts

load_dotenv()
logger = logging.getLogger("editorial_rag.retrieval")

SIMILARITY_THRESHOLD = float(os.environ.get("SIMILARITY_THRESHOLD", "0.60"))

def retrieve_chunks(
    query: str,
    top_k: int = 5,
    source_filter: str | None = None,
) -> list[dict]:
    database_url = os.environ["DATABASE_URL"]
    query_embeddings = embed_texts([query])
    if not query_embeddings:
        return []
    query_vector = query_embeddings[0]

    results = []
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            if source_filter:
                cur.execute(
                    """
                    SELECT id, source, chunk_text, metadata,
                           1 - (embedding <=> %s::vector) AS similarity
                    FROM article_chunks
                    WHERE source = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_vector, source_filter, query_vector, top_k),
                )
            else:
                cur.execute(
                    """
                    SELECT id, source, chunk_text, metadata,
                           1 - (embedding <=> %s::vector) AS similarity
                    FROM article_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_vector, query_vector, top_k),
                )
            rows = cur.fetchall()

    for row in rows:
        chunk_id, source, chunk_text, metadata, similarity = row
        results.append({
            "id": chunk_id,
            "source": source,
            "chunk_text": chunk_text,
            "metadata": metadata,
            "similarity": float(similarity),
        })

    return results


def filter_relevant_chunks(
    chunks: list[dict],
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[dict]:
    """Keep only retrieved chunks whose similarity score meets the
    configured relevance threshold, so low-confidence matches are not
    treated as valid context for generation. Chunks without a similarity
    score are excluded, since relevance can't be verified. Order of the
    surviving chunks is preserved."""
    return [
        chunk for chunk in chunks
        if chunk.get("similarity") is not None and chunk["similarity"] >= threshold
    ]


def get_chunks_for_request(chunk_ids: list[int]) -> list[dict]:
    if not chunk_ids:
        return []
    database_url = os.environ["DATABASE_URL"]
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, source, chunk_text, metadata FROM article_chunks WHERE id = ANY(%s)",
                (chunk_ids,),
            )
            rows = cur.fetchall()

    rows_by_id = {row[0]: row for row in rows}
    results = []
    for chunk_id in chunk_ids:
        row = rows_by_id.get(chunk_id)
        if row:
            results.append({
                "id": row[0],
                "source": row[1],
                "chunk_text": row[2],
                "metadata": row[3],
            })
    return results
