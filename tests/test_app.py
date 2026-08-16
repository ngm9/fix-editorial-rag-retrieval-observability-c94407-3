import os
import sys
from unittest.mock import MagicMock, patch

import pytest

os.environ.setdefault("DATABASE_URL", "postgresql://courseuser:coursepass@localhost:5432/coursedb")
os.environ.setdefault("OPENAI_API_KEY", "test-key")


def test_generate_answer_returns_fallback_when_no_chunks():
    from app.generation import generate_answer, FALLBACK_ANSWER

    answer, citations = generate_answer("What is the streaming revenue?", [])
    assert answer == FALLBACK_ANSWER
    assert citations == []


def test_extract_citations_deduplicates_sources():
    from app.generation import extract_citations

    chunks = [
        {"source": "sample_doc_1.md", "chunk_text": "text a"},
        {"source": "sample_doc_1.md", "chunk_text": "text b"},
        {"source": "sample_doc_2.md", "chunk_text": "text c"},
    ]
    citations = extract_citations(chunks)
    assert citations == ["sample_doc_1.md", "sample_doc_2.md"]
    assert len(citations) == 2


# def test_evaluation_recall_at_k_not_implemented():
#     from app.evaluation import compute_recall_at_k

#     result = compute_recall_at_k(["sample_doc_1.md", "sample_doc_2.md"], "sample_doc_1.md", k=5)
#     assert result is None or isinstance(result, float), (
#         "compute_recall_at_k must return a float between 0.0 and 1.0"
#     )


# def test_evaluation_mrr_not_implemented():
#     from app.evaluation import compute_mrr

#     result = compute_mrr(["sample_doc_2.md", "sample_doc_1.md"], "sample_doc_1.md")
#     assert result is None or isinstance(result, float), (
#         "compute_mrr must return a float between 0.0 and 1.0"
#     )


def test_split_into_chunks_produces_non_empty_chunks():
    from app.ingestion import split_into_chunks

    text = "word " * 300
    chunks = split_into_chunks(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) > 0 for c in chunks)


def test_answer_endpoint_empty_question(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    response = client.post("/api/research/answer", json={"question": ""})
    assert response.status_code == 400



def _fake_db_cursor(rows):
    """Minimal cursor stub that records every execute() call so tests can
    assert on how many queries were issued."""
    from unittest.mock import MagicMock

    cursor = MagicMock()
    cursor.__enter__ = MagicMock(return_value=cursor)
    cursor.__exit__ = MagicMock(return_value=False)
    cursor.fetchall.return_value = rows
    return cursor


def _fake_db_conn(cursor):
    from unittest.mock import MagicMock

    conn = MagicMock()
    conn.__enter__ = MagicMock(return_value=conn)
    conn.__exit__ = MagicMock(return_value=False)
    conn.cursor.return_value = cursor
    return conn


def test_get_chunks_for_request_zero_ids_issues_no_query():
    from app.retrieval import get_chunks_for_request

    with patch("app.retrieval.psycopg.connect") as mock_connect:
        result = get_chunks_for_request([])

    assert result == []
    mock_connect.assert_not_called()


def test_get_chunks_for_request_uses_single_query_for_many_ids():
    from app.retrieval import get_chunks_for_request

    chunk_ids = list(range(1, 21))  # 20 ids
    rows = [(i, f"source_{i}.md", f"text {i}", {}) for i in chunk_ids]
    cursor = _fake_db_cursor(rows)
    conn = _fake_db_conn(cursor)

    with patch("app.retrieval.psycopg.connect", return_value=conn):
        result = get_chunks_for_request(chunk_ids)

    # The core regression check: exactly one query for 20 ids, not 20.
    assert cursor.execute.call_count == 1
    query, params = cursor.execute.call_args[0]
    assert "ANY(" in query
    assert params == (chunk_ids,)
    assert len(result) == 20


def test_get_chunks_for_request_single_id_still_one_query():
    from app.retrieval import get_chunks_for_request

    rows = [(5, "doc.md", "text", {})]
    cursor = _fake_db_cursor(rows)
    conn = _fake_db_conn(cursor)

    with patch("app.retrieval.psycopg.connect", return_value=conn):
        result = get_chunks_for_request([5])

    assert cursor.execute.call_count == 1
    assert result == [{"id": 5, "source": "doc.md", "chunk_text": "text", "metadata": {}}]


def test_get_chunks_for_request_preserves_input_order():
    from app.retrieval import get_chunks_for_request

    # DB returns rows in a different order than requested.
    rows = [(3, "c.md", "text c", {}), (1, "a.md", "text a", {}), (2, "b.md", "text b", {})]
    cursor = _fake_db_cursor(rows)
    conn = _fake_db_conn(cursor)

    with patch("app.retrieval.psycopg.connect", return_value=conn):
        result = get_chunks_for_request([1, 2, 3])

    assert [c["id"] for c in result] == [1, 2, 3]


def test_get_chunks_for_request_skips_missing_ids():
    from app.retrieval import get_chunks_for_request

    rows = [(1, "a.md", "text a", {})]  # id 999 doesn't exist
    cursor = _fake_db_cursor(rows)
    conn = _fake_db_conn(cursor)

    with patch("app.retrieval.psycopg.connect", return_value=conn):
        result = get_chunks_for_request([1, 999])

    assert cursor.execute.call_count == 1
    assert [c["id"] for c in result] == [1]


def test_get_chunks_for_request_handles_duplicate_ids():
    from app.retrieval import get_chunks_for_request

    rows = [(1, "a.md", "text a", {})]
    cursor = _fake_db_cursor(rows)
    conn = _fake_db_conn(cursor)

    with patch("app.retrieval.psycopg.connect", return_value=conn):
        result = get_chunks_for_request([1, 1])

    assert cursor.execute.call_count == 1
    assert [c["id"] for c in result] == [1, 1]
