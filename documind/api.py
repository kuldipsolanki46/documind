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
from .rag import Chunk, generate_answer, invalid_citations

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
            return {"answer":"No matching evidence.","hits":[],"invalid_citations":[]}
        key, model = os.getenv("OPENROUTER_API_KEY"), os.getenv("OPENROUTER_MODEL")
        if not key or not model:
            raise HTTPException(503,"Configure OPENROUTER_API_KEY and OPENROUTER_MODEL, or use Search.")
        evidence=[(Chunk(h["filename"],h["page"],h["text"]),h["cosine"] or 0) for h in hits]
        try:
            answer=generate_answer(q.question,evidence,key,model)
        except RuntimeError as exc:
            raise HTTPException(502,str(exc)) from exc
        return {"answer":answer,"hits":hits,"invalid_citations":invalid_citations(answer,len(hits))}

    app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1]/"static",html=True),name="ui")
    return app

app=create_app()
