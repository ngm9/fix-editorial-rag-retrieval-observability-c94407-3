import os
import sys
from unittest.mock import MagicMock, patch

import pytest

os.environ.setdefault("DATABASE_URL", "postgresql://courseuser:coursepass@localhost:5432/coursedb")
os.environ.setdefault("OPENAI_API_KEY", "test-key")


def test_generate_answer_returns_fallback_when_no_chunks():
    from app.generation import generate_answer, FALLBACK_ANSWER

    answer, citations, prompt_tokens = generate_answer("What is the streaming revenue?", [])
    assert answer == FALLBACK_ANSWER
    assert citations == []
    assert prompt_tokens is None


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


def test_answer_endpoint_emits_structured_observability_log(monkeypatch, caplog):
    from fastapi.testclient import TestClient
    import app.main as main_module

    fake_chunks = [
        {"id": 1, "source": "sample_doc_1.md", "chunk_text": "text a", "similarity": 0.91},
        {"id": 2, "source": "sample_doc_2.md", "chunk_text": "text b", "similarity": 0.88},
    ]
    monkeypatch.setattr(main_module, "retrieve_chunks", lambda q, top_k=5: fake_chunks)
    monkeypatch.setattr(
        main_module, "generate_answer",
        lambda q, chunks: ("Streaming revenue was $X.", ["sample_doc_1.md"], 123),
    )

    client = TestClient(main_module.app)
    with caplog.at_level("INFO", logger="editorial_rag"):
        response = client.post("/api/research/answer", json={"question": "What is streaming revenue?"})

    assert response.status_code == 200
    request_id = response.json()["request_id"]

    records = [json.loads(r.message) for r in caplog.records if r.message.startswith("{")]
    matching = [r for r in records if r.get("request_id") == request_id]
    assert len(matching) == 1
    entry = matching[0]

    for field in (
        "request_id", "retrieval_ms", "generation_ms", "prompt_tokens",
        "chunk_ids", "retrieved_count", "retrieval_status", "generation_status",
    ):
        assert field in entry

    assert entry["retrieval_status"] == "ok"
    assert entry["generation_status"] == "ok"
    assert entry["chunk_ids"] == [1, 2]
    assert entry["retrieved_count"] == 2
    assert entry["prompt_tokens"] == 123
    assert isinstance(entry["retrieval_ms"], (int, float))
    assert isinstance(entry["generation_ms"], (int, float))
    assert "chunk_text" not in json.dumps(entry)  # no raw article content logged


def test_answer_endpoint_logs_and_reraises_on_retrieval_failure(monkeypatch, caplog):
    from fastapi.testclient import TestClient
    import app.main as main_module

    def boom(q, top_k=5):
        raise RuntimeError("db unavailable")

    monkeypatch.setattr(main_module, "retrieve_chunks", boom)
    client = TestClient(main_module.app, raise_server_exceptions=False)

    with caplog.at_level("INFO", logger="editorial_rag"):
        response = client.post("/api/research/answer", json={"question": "Any question?"})

    assert response.status_code == 500
    records = [json.loads(r.message) for r in caplog.records if r.message.startswith("{")]
    assert any(
        r.get("retrieval_status") == "error" and r.get("retrieval_error") == "RuntimeError"
        for r in records
    )


def test_answer_endpoint_logs_and_reraises_on_generation_failure(monkeypatch, caplog):
    from fastapi.testclient import TestClient
    import app.main as main_module

    monkeypatch.setattr(main_module, "retrieve_chunks", lambda q, top_k=5: [
        {"id": 7, "source": "sample_doc_1.md", "chunk_text": "text", "similarity": 0.7}
    ])

    def boom(q, chunks):
        raise ValueError("llm call failed")

    monkeypatch.setattr(main_module, "generate_answer", boom)
    client = TestClient(main_module.app, raise_server_exceptions=False)

    with caplog.at_level("INFO", logger="editorial_rag"):
        response = client.post("/api/research/answer", json={"question": "Any question?"})

    assert response.status_code == 500
    records = [json.loads(r.message) for r in caplog.records if r.message.startswith("{")]
    matching = [r for r in records if r.get("generation_status") == "error"]
    assert len(matching) == 1
    assert matching[0]["generation_error"] == "ValueError"
    assert matching[0]["retrieval_status"] == "ok"  # retrieval succeeded before generation failed
    assert matching[0]["chunk_ids"] == [7]

    with patch("app.retrieval.psycopg.connect", return_value=conn):
        result = get_chunks_for_request([1, 1])

    assert cursor.execute.call_count == 1
    assert [c["id"] for c in result] == [1, 1]



# --- Retrieval safety: similarity threshold filtering ---


def test_filter_relevant_chunks_keeps_high_similarity():
    from app.retrieval import filter_relevant_chunks

    chunks = [{"id": 1, "similarity": 0.9}, {"id": 2, "similarity": 0.75}]
    result = filter_relevant_chunks(chunks, threshold=0.6)
    assert result == chunks


def test_filter_relevant_chunks_drops_low_similarity():
    from app.retrieval import filter_relevant_chunks

    chunks = [{"id": 1, "similarity": 0.3}, {"id": 2, "similarity": 0.1}]
    assert filter_relevant_chunks(chunks, threshold=0.6) == []


def test_filter_relevant_chunks_mixed_results_preserves_order():
    from app.retrieval import filter_relevant_chunks

    chunks = [
        {"id": 1, "similarity": 0.9},
        {"id": 2, "similarity": 0.2},
        {"id": 3, "similarity": 0.7},
    ]
    result = filter_relevant_chunks(chunks, threshold=0.6)
    assert [c["id"] for c in result] == [1, 3]


def test_filter_relevant_chunks_empty_input():
    from app.retrieval import filter_relevant_chunks

    assert filter_relevant_chunks([], threshold=0.6) == []


def test_filter_relevant_chunks_missing_similarity_excluded():
    from app.retrieval import filter_relevant_chunks

    chunks = [{"id": 1}, {"id": 2, "similarity": 0.9}]
    result = filter_relevant_chunks(chunks, threshold=0.6)
    assert [c["id"] for c in result] == [2]


def test_answer_endpoint_high_similarity_uses_normal_generation(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main_module
    import app.generation as generation_module

    fake_chunks = [
        {"id": 1, "source": "sample_doc_1.md", "chunk_text": "relevant text", "similarity": 0.85},
    ]
    monkeypatch.setattr(main_module, "retrieve_chunks", lambda q, top_k=5: fake_chunks)

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content="Real answer [1]."))]
    mock_response.usage = MagicMock(prompt_tokens=42)
    mock_client.chat.completions.create.return_value = mock_response
    monkeypatch.setattr(generation_module, "OpenAI", lambda api_key: mock_client)

    client = TestClient(main_module.app)
    response = client.post("/api/research/answer", json={"question": "Relevant question?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Real answer [1]."
    assert body["citations"] == ["sample_doc_1.md"]
    mock_client.chat.completions.create.assert_called_once()


def test_answer_endpoint_low_similarity_returns_fallback_without_llm_call(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main_module
    import app.generation as generation_module
    from app.generation import FALLBACK_ANSWER

    low_conf_chunks = [
        {"id": 1, "source": "sample_doc_1.md", "chunk_text": "irrelevant text", "similarity": 0.20},
    ]
    monkeypatch.setattr(main_module, "retrieve_chunks", lambda q, top_k=5: low_conf_chunks)

    mock_client = MagicMock()
    monkeypatch.setattr(generation_module, "OpenAI", lambda api_key: mock_client)

    client = TestClient(main_module.app)
    response = client.post("/api/research/answer", json={"question": "Off-topic question?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == FALLBACK_ANSWER
    assert body["citations"] == []
    mock_client.chat.completions.create.assert_not_called()


def test_answer_endpoint_no_results_returns_fallback_without_llm_call(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main_module
    import app.generation as generation_module
    from app.generation import FALLBACK_ANSWER

    monkeypatch.setattr(main_module, "retrieve_chunks", lambda q, top_k=5: [])

    mock_client = MagicMock()
    monkeypatch.setattr(generation_module, "OpenAI", lambda api_key: mock_client)

    client = TestClient(main_module.app)
    response = client.post("/api/research/answer", json={"question": "Nothing covers this topic."})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == FALLBACK_ANSWER
    assert body["citations"] == []
    mock_client.chat.completions.create.assert_not_called()


def test_answer_endpoint_mixed_results_uses_only_relevant_chunks(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main_module
    import app.generation as generation_module

    mixed_chunks = [
        {"id": 1, "source": "sample_doc_1.md", "chunk_text": "relevant", "similarity": 0.85},
        {"id": 2, "source": "sample_doc_2.md", "chunk_text": "irrelevant", "similarity": 0.10},
    ]
    monkeypatch.setattr(main_module, "retrieve_chunks", lambda q, top_k=5: mixed_chunks)

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content="Answer [1]."))]
    mock_response.usage = MagicMock(prompt_tokens=10)
    mock_client.chat.completions.create.return_value = mock_response
    monkeypatch.setattr(generation_module, "OpenAI", lambda api_key: mock_client)

    client = TestClient(main_module.app)
    response = client.post("/api/research/answer", json={"question": "Mixed relevance question?"})

    assert response.status_code == 200
    body = response.json()
    # only the relevant source's chunk contributes a citation
    assert body["citations"] == ["sample_doc_1.md"]

    # confirm the low-similarity chunk's text never reached the prompt sent to the LLM
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    prompt_sent = call_kwargs["messages"][1]["content"]
    assert "relevant" in prompt_sent
    assert "irrelevant" not in prompt_sent
