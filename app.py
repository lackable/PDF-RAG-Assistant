"""FastAPI server for the conversational PDF RAG assistant."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from typing import Any, AsyncGenerator
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
import session_store
from generator.gemini_generator import (
    stream_followup_answer,
    stream_greeting,
    stream_query_answer,
)
from generator.history_builder import build_history_context
from generator.query_builder import build_master_query
from generator.state_classifier import classify_state
from pipeline.retriever import search
from pipeline import chroma_store, corpus_manifest, docstore


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="PDF RAG Assistant", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def security_boundary(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > config.MAX_REQUEST_BYTES:
                return JSONResponse(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    content={"detail": "Request body is too large."},
                )
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid request."})
    elif request.method in {"POST", "PUT", "PATCH"}:
        body = await request.body()
        if len(body) > config.MAX_REQUEST_BYTES:
            return JSONResponse(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                content={"detail": "Request body is too large."},
            )

    if request.url.path.startswith("/api/") and config.APP_API_KEY:
        supplied_key = request.headers.get("X-API-Key", "")
        if not secrets.compare_digest(supplied_key, config.APP_API_KEY):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "A valid API key is required."},
                headers={"X-API-Key-Required": "true"},
            )

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
        "object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
    )
    return response


app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=config.MAX_QUERY_CHARS)
    top_k: int = Field(default=5, ge=1, le=config.MAX_TOP_K)
    filter_pdf_stems: list[str] | None = Field(default=None, max_length=100)


class GenerateRequest(SearchRequest):
    pass


class ChatRequest(BaseModel):
    session_id: UUID
    query: str = Field(min_length=1, max_length=config.MAX_QUERY_CHARS)
    top_k: int = Field(default=5, ge=1, le=config.MAX_TOP_K)
    filter_pdf_stems: list[str] | None = Field(default=None, max_length=100)


class CreateSessionRequest(BaseModel):
    name: str | None = Field(default=None, max_length=config.MAX_SESSION_NAME_CHARS)


class RenameSessionRequest(BaseModel):
    name: str = Field(min_length=1, max_length=config.MAX_SESSION_NAME_CHARS)


def _clean_query(query: str) -> str:
    cleaned = query.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Query must not be empty.")
    return cleaned


def _parse_sse(sse_line: str) -> dict[str, Any] | None:
    try:
        if sse_line.startswith("data: "):
            return json.loads(sse_line[6:])
    except (TypeError, json.JSONDecodeError):
        logger.warning("Ignoring malformed internal SSE event")
    return None


def _source_summaries(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    corpus_version = corpus_manifest.read().get("corpus_version")
    return [
        {
            "chunk_id": chunk.get("id", ""),
            "pdf_name": chunk.get("metadata", {}).get("source_file", "Unknown"),
            "page_numbers": chunk.get("metadata", {}).get("page_numbers", ""),
            "element_type": chunk.get("metadata", {}).get("element_type", "text"),
            "rerank_score": chunk.get("rerank_score"),
            "rrf_score": chunk.get("rrf_score"),
            "retrieval_source": chunk.get("retrieval_source", ""),
            "excerpt": chunk.get("raw_content") or chunk.get("content", ""),
            "corpus_version": corpus_version,
        }
        for chunk in chunks
    ]


async def _relay_generation(
    stream: AsyncGenerator[str, None],
    accumulator: dict[str, Any],
) -> AsyncGenerator[str, None]:
    async for sse in stream:
        event = _parse_sse(sse)
        if event:
            if event.get("type") == "token":
                accumulator["output"] += str(event.get("token", ""))
            elif event.get("type") == "usage":
                accumulator["usage"] = {
                    "input_tokens": event.get("input_tokens"),
                    "output_tokens": event.get("output_tokens"),
                }
            elif event.get("type") == "error":
                accumulator["status"] = "error"
        yield sse


@app.get("/")
async def serve_index():
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "version": app.version}


@app.get("/ready")
async def readiness():
    def inspect_corpus():
        store = docstore._load_store()
        docstore_count = len(store.get("chunks", []))
        vector_count = chroma_store.collection.count()
        manifest = corpus_manifest.read()
        manifest_count = manifest.get("chunk_count")
        ready = (
            manifest.get("status") not in {"updating", "failed"}
            and docstore_count == vector_count
            and (manifest_count is None or manifest_count == docstore_count)
        )
        return ready, docstore_count, vector_count, manifest.get("status", "unknown")

    ready, document_chunks, vectors, corpus_status = await asyncio.to_thread(
        inspect_corpus
    )
    payload = {
        "status": "ready" if ready else "not_ready",
        "corpus_status": corpus_status,
        "docstore_chunks": document_chunks,
        "vectors": vectors,
    }
    return JSONResponse(status_code=200 if ready else 503, content=payload)


@app.get("/api/sessions")
async def api_list_sessions():
    return await asyncio.to_thread(session_store.list_sessions)


@app.post("/api/sessions", status_code=201)
async def api_create_session(req: CreateSessionRequest):
    return await asyncio.to_thread(session_store.create_session, req.name)


@app.delete("/api/sessions/{session_id}")
async def api_delete_session(session_id: UUID):
    deleted = await asyncio.to_thread(session_store.delete_session, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted"}


@app.get("/api/sessions/{session_id}/history")
async def api_get_session_history(session_id: UUID):
    history = await asyncio.to_thread(session_store.get_history, session_id)
    if history is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return history


@app.patch("/api/sessions/{session_id}/rename")
async def api_rename_session(session_id: UUID, req: RenameSessionRequest):
    renamed = await asyncio.to_thread(session_store.rename_session, session_id, req.name)
    if not renamed:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "renamed"}


@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    query = _clean_query(req.query)
    history = await asyncio.to_thread(session_store.get_history, req.session_id)
    if history is None:
        raise HTTPException(status_code=404, detail="Session not found")

    recent_window = history[-config.MAX_HISTORY_MESSAGES :]

    async def event_generator():
        start_time = time.perf_counter()
        agent_state = "query"
        accumulator: dict[str, Any] = {
            "output": "",
            "usage": {},
            "status": "complete",
        }
        sources: list[dict[str, Any]] = []

        try:
            agent_state = await classify_state(query, recent_window)
            yield f"data: {json.dumps({'type': 'state', 'state': agent_state})}\n\n"

            if agent_state == "greeting":
                async for sse in _relay_generation(
                    stream_greeting(query), accumulator
                ):
                    yield sse
            else:
                retrieval_query = query
                if agent_state == "follow_up":
                    has_prior_query = any(
                        message.get("agent_state") == "query" for message in history
                    )
                    if has_prior_query:
                        retrieval_query = build_master_query(history, query)
                    else:
                        agent_state = "query"
                    yield f"data: {json.dumps({'type': 'master_query', 'master_query': retrieval_query})}\n\n"

                chunks = await asyncio.to_thread(
                    search,
                    query=retrieval_query,
                    top_k=req.top_k,
                    filter_pdf_stems=req.filter_pdf_stems,
                )
                sources = _source_summaries(chunks)
                yield f"data: {json.dumps({'type': 'chunks', 'chunks': chunks})}\n\n"

                if agent_state == "follow_up":
                    history_context = build_history_context(history)
                    generation = stream_followup_answer(
                        query, chunks, history_context
                    )
                else:
                    generation = stream_query_answer(query, chunks)

                async for sse in _relay_generation(generation, accumulator):
                    yield sse

                cited = {
                    int(number)
                    for number in re.findall(r"\[(\d+)\]", accumulator["output"])
                }
                invalid = sorted(number for number in cited if number > len(sources))
                if invalid:
                    accumulator["status"] = "citation_warning"
                    yield f"data: {json.dumps({'type': 'warning', 'message': 'The answer contained invalid citation numbers.', 'invalid_citations': invalid})}\n\n"

        except asyncio.CancelledError:
            accumulator["status"] = "cancelled"
            raise
        except Exception:
            accumulator["status"] = "error"
            logger.exception("Unhandled error in chat stream")
            yield f"data: {json.dumps({'type': 'error', 'message': 'The request could not be completed.'})}\n\n"
        finally:
            elapsed = round(time.perf_counter() - start_time, 2)
            try:
                # This short local transaction is intentionally synchronous so
                # cancellation cannot interrupt persistence after a disconnect.
                session_store.append_message(
                    session_id=req.session_id,
                    agent_state=agent_state,
                    input_text=query,
                    output_text=accumulator["output"],
                    input_tokens=accumulator["usage"].get("input_tokens"),
                    output_tokens=accumulator["usage"].get("output_tokens"),
                    time_taken_s=elapsed,
                    sources=sources,
                    status=accumulator["status"],
                )
                if not history:
                    auto_name = session_store.auto_name_from_message(query)
                    session_store.rename_session(req.session_id, auto_name)
            except Exception:
                logger.exception("Failed to persist streamed chat response")

        yield f"data: {json.dumps({'type': 'done', 'status': accumulator['status']})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/search")
async def api_search(req: SearchRequest):
    query = _clean_query(req.query)
    try:
        results = await asyncio.to_thread(
            search,
            query=query,
            top_k=req.top_k,
            filter_pdf_stems=req.filter_pdf_stems,
        )
        return {"query": query, "results": results}
    except Exception:
        logger.exception("Search endpoint failed")
        raise HTTPException(status_code=500, detail="Search failed")


@app.post("/api/generate", deprecated=True)
async def api_generate(req: GenerateRequest):
    query = _clean_query(req.query)

    async def event_generator():
        try:
            chunks = await asyncio.to_thread(
                search,
                query=query,
                top_k=req.top_k,
                filter_pdf_stems=req.filter_pdf_stems,
            )
            yield f"data: {json.dumps({'type': 'chunks', 'chunks': chunks})}\n\n"
            async for event in stream_query_answer(query, chunks):
                yield event
        except Exception:
            logger.exception("Legacy generation endpoint failed")
            yield f"data: {json.dumps({'type': 'error', 'message': 'Generation failed.'})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.on_event("startup")
async def startup_notice():
    if not config.APP_API_KEY and config.APP_HOST not in {"127.0.0.1", "localhost"}:
        logger.warning(
            "APP_API_KEY is not configured while APP_HOST is network-accessible."
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=config.APP_HOST,
        port=config.APP_PORT,
        reload=config.APP_RELOAD,
    )
