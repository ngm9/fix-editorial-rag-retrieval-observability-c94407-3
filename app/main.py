import logging
import os
import uuid
from datetime import datetime,timezone
import json
import time 
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from app.generation import generate_answer
from app.retrieval import retrieve_chunks, get_chunks_for_request, filter_relevant_chunks

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("editorial_rag")
app = FastAPI(title="Editorial Research Assistant")


class ResearchRequest(BaseModel):
    question: str
    top_k: int = 5


class ResearchResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[str]


class DebugChunk(BaseModel):
    chunk_id: int
    source: str
    chunk_text: str
    similarity: float | None = None


class DebugResponse(BaseModel):
    request_id: str
    chunks: list[DebugChunk]
    page: int
    page_size: int
    total: int


_request_store: dict[str, list[dict]] = {}


@app.post("/api/research/answer", response_model=ResearchResponse)
def answer_research_question(body: ResearchRequest):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    request_id = str(uuid.uuid4())
    record: dict = {
        "event": "research_answer_request",
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "retrieval_ms": None,
        "generation_ms": None,
        "prompt_tokens": None,
        "chunk_ids": [],
        "retrieved_count": 0,
        "retrieval_status": "not_started",
        "generation_status": "not_started",
    }

    chunks: list[dict] = []
    retrieval_start = time.perf_counter()
    try:
        chunks = retrieve_chunks(body.question, top_k=body.top_k)
        record["retrieval_status"] = "ok"
    except Exception as exc:
        record["retrieval_status"] = "error"
        record["retrieval_error"] = type(exc).__name__
        record["retrieval_ms"] = round((time.perf_counter() - retrieval_start) * 1000, 2)
        logger.info(json.dumps(record))
        raise
    record["retrieval_ms"] = round((time.perf_counter() - retrieval_start) * 1000, 2)
    raw_retrieved_count = len(chunks)
    chunks = filter_relevant_chunks(chunks)
    record["chunk_ids"] = [c.get("id") for c in chunks]
    record["retrieved_count"] = len(chunks)
    record["raw_retrieved_count"] = raw_retrieved_count

    generation_start = time.perf_counter()
    try:
        answer, citations, prompt_tokens = generate_answer(body.question, chunks)
        record["generation_status"] = "ok"
        record["prompt_tokens"] = prompt_tokens
    except Exception as exc:
        record["generation_status"] = "error"
        record["generation_error"] = type(exc).__name__
        record["generation_ms"] = round((time.perf_counter() - generation_start) * 1000, 2)
        logger.info(json.dumps(record))
        raise
    record["generation_ms"] = round((time.perf_counter() - generation_start) * 1000, 2)

    logger.info(json.dumps(record))

    _request_store[request_id] = chunks

    return ResearchResponse(
        request_id=request_id,
        answer=answer,
        citations=citations,
    )


@app.get("/internal/rag/debug", response_model=DebugResponse)
def debug_request(
    request_id: str = Query(...),
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
):
    if request_id not in _request_store:
        raise HTTPException(status_code=404, detail="Request ID not found.")

    all_chunks = _request_store[request_id]
    total = len(all_chunks)
    start = (page - 1) * page_size
    end = start + page_size
    page_chunks = all_chunks[start:end]

    debug_chunks = [
        DebugChunk(
            chunk_id=c.get("id", 0),
            source=c.get("source", ""),
            chunk_text=c.get("chunk_text", ""),
            similarity=c.get("similarity"),
        )
        for c in page_chunks
    ]

    return DebugResponse(
        request_id=request_id,
        chunks=debug_chunks,
        page=page,
        page_size=page_size,
        total=total,
    )
