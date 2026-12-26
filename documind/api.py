"""Local-only FastAPI interface. No authentication; do not expose publicly."""
import os
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal
from starlette.concurrency import run_in_threadpool
from .embeddings import get_embedder
from .store import Store, MAX_BYTES
from .rag import Chunk, generate_answer, invalid_citations, ModelAPIError

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["dense","keyword","hybrid"] = "hybrid"
    document_ids: list[int] | None = Field(default=None, max_length=100)

def create_app(store=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.store = store if store is not None else Store(
            os.getenv("DOCUMIND_DB", "data/documind.db"),
            get_embedder(os.getenv("DOCUMIND_EMBEDDING", "hash")))
        yield
    app = FastAPI(title="DocuMind", version="2.0", lifespan=lifespan)

    def checked(request, q):
        try:
            return request.app.state.store.search(q.question,q.k,q.mode,q.document_ids)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/health")
    def health(request: Request):
        return {"status":"ok","embedding":request.app.state.store.embed.name}

    @app.get("/api/documents")
    def list_docs(request: Request):
        return request.app.state.store.documents()

    @app.post("/api/documents")
    async def upload(request: Request, file: UploadFile = File(...)):
        try:
            data = await file.read(MAX_BYTES+1)
            filename = (file.filename or "document.pdf").replace("\\","/").split("/")[-1][:180]
            return await run_in_threadpool(request.app.state.store.ingest, filename, data)
        except ValueError as exc:
            raise HTTPException(400,str(exc)) from exc
        finally:
            await file.close()

    @app.delete("/api/documents/{docid}")
    def delete(request: Request, docid: int):
        if not request.app.state.store.delete(docid):
            raise HTTPException(404,"Document not found")
        return {"deleted":docid}

    @app.post("/api/search")
    def search(request: Request, q: Query):
        return {"hits":checked(request,q),"mode":q.mode}

    @app.post("/api/ask")
    def ask(request: Request, q: Query):
        hits = checked(request,q)
        if not hits:
            return {"answer":"No matching evidence.","hits":[],"invalid_citations":[],
                    "generation_status":"no_evidence"}
        key = os.getenv("OPENROUTER_API_KEY")
        model = os.getenv("OPENROUTER_MODEL")
        fallback = os.getenv("OPENROUTER_FALLBACK_MODEL")

        def degraded(warning):
            return {"answer": None, "hits": hits,
                    "invalid_citations": [],
                    "generation_status": "unavailable",
                    "warning": warning}

        if not key or not model:
            return degraded("AI is not configured. Showing retrieved evidence.")

        evidence = [(Chunk(h["filename"], h["page"], h["text"]),
                     h["cosine"] or 0) for h in hits]

        used_fallback = False
        try:
            answer = generate_answer(q.question, evidence, key, model)
        except ModelAPIError as exc:
            if not exc.retryable or not fallback or fallback == model:
                return degraded(f"{exc} Showing retrieved evidence.")
            try:
                answer = generate_answer(q.question, evidence, key, fallback)
                used_fallback = True
            except RuntimeError:
                return degraded("Both AI models unavailable. Showing retrieved evidence.")
        except RuntimeError:
            return degraded("AI response unavailable. Showing retrieved evidence.")

        return {"answer": answer, "hits": hits,
                "invalid_citations": invalid_citations(answer, len(hits)),
                "generation_status": "fallback" if used_fallback else "generated",
                "model_route": fallback if used_fallback else model}

    app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1]/"static",html=True),name="ui")
    return app

app=create_app()
