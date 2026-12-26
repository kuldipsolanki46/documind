"""Local application and bounded public demo modes."""
import asyncio
import re
from urllib.parse import unquote
from contextlib import suppress
import os
import tempfile
import time
from collections import deque
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Literal
from starlette.concurrency import run_in_threadpool
from .embeddings import get_embedder
from .store import Store, MAX_BYTES
from .rag import Chunk, generate_answer, invalid_citations, ModelAPIError
from .sessions import Sessions, COOKIE, IDLE_SECONDS, MAX_DOCUMENTS, MAX_SESSION_CHUNKS, read_public_pdf
from .public_pdf import MAX_UPLOAD

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["dense","keyword","hybrid"] = "hybrid"
    document_ids: list[int] | None = Field(default=None, max_length=100)

def create_app(store=None, public_demo=None, interactive_demo=None):
    demo = os.getenv("DOCUMIND_PUBLIC_DEMO", "0") == "1" if public_demo is None else public_demo
    interactive = (os.getenv("DOCUMIND_PUBLIC_INTERACTIVE", "0") == "1"
                   if interactive_demo is None else interactive_demo)
    if interactive and not demo:
        raise ValueError("Interactive public mode requires DOCUMIND_PUBLIC_DEMO=1.")
    if demo and store is not None:
        raise ValueError("Public demo must use its isolated sample database.")

    @asynccontextmanager
    async def lifespan(app):
        if demo:
            # Never open the configured private database in public mode.
            with tempfile.TemporaryDirectory(prefix="documind-demo-") as folder:
                app.state.store = Store(Path(folder) / "demo.db",
                    get_embedder(os.getenv("DOCUMIND_EMBEDDING", "hash")))
                sample = Path(__file__).resolve().parents[1] / "sample/os_notes.pdf"
                app.state.store.ingest(sample.name, sample.read_bytes())
                if interactive:
                    app.state.sessions = Sessions(Path(folder) / "sessions", app.state.store.embed, sample)
                    app.state.sessions.root.mkdir()

                    async def cleanup():
                        while True:
                            await asyncio.sleep(30)
                            app.state.sessions.reap()

                    task = asyncio.create_task(cleanup())
                    try:
                        yield
                    finally:
                        task.cancel()
                        with suppress(asyncio.CancelledError):
                            await task
                else:
                    yield
        else:
            app.state.store = store if store is not None else Store(
                os.getenv("DOCUMIND_DB", "data/documind.db"),
                get_embedder(os.getenv("DOCUMIND_EMBEDDING", "hash")))
            yield
    app = FastAPI(title="DocuMind", version="2.2", lifespan=lifespan,
                  docs_url=None if demo else "/docs",
                  redoc_url=None if demo else "/redoc",
                  openapi_url=None if demo else "/openapi.json")
    requests = deque()
    all_operations = deque()
    ai_requests = deque()
    active = 0
    uploading = False
    generating = False

    def limited(queue, maximum, now):
        while queue and queue[0] <= now - 60:
            queue.popleft()
        if len(queue) >= maximum:
            return True
        queue.append(now)
        return False

    def error(message, code):
        return JSONResponse({"detail": message}, status_code=code,
                            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    def busy():
        response = error("Demo busy. Try again in a minute.", 429)
        response.headers["Retry-After"] = "60"
        return response

    def get_store(request):
        return request.state.session.store if interactive else request.app.state.store

    @app.middleware("http")
    async def demo_guard(request: Request, call_next):
        nonlocal active, uploading, generating
        method, path = request.method, request.url.path
        session = None
        token = None
        is_upload = method == "POST" and path == "/api/documents"
        tracked = False
        is_ai = method == "POST" and path == "/api/ask" and bool(request.headers.get("X-DocuMind-Key"))
        if demo:
            allowed_post = path in {"/api/search", "/api/ask"} or (interactive and is_upload)
            allowed_delete = interactive and method == "DELETE" and bool(re.fullmatch(r"/api/documents/[0-9]+", path))
            if method not in {"GET", "HEAD"} and not (method == "POST" and allowed_post) and not allowed_delete:
                return error("Public demo operation not allowed." if interactive else "Public demo library is read-only.", 403)
            if method == "POST":
                try:
                    size = int(request.headers.get("content-length", "-1"))
                except ValueError:
                    size = -1
                limit = MAX_UPLOAD if interactive and is_upload else 16_384
                if not 0 <= size <= limit:
                    return error("PDF body must be at most 2 MiB." if is_upload else
                                 "Query body must be at most 16 KiB with Content-Length.", 413)
                if limited(requests, 60, time.monotonic()):
                    return busy()
            if interactive and path.startswith("/api/") and path != "/api/health":
                # Custom request header + SameSite=Strict cookie + no CORS:
                # cross-site HTML forms cannot perform a session mutation.
                if method not in {"GET", "HEAD"} and request.headers.get("X-DocuMind-Session") != "1":
                    return error("Missing demo request header.", 403)
                now = time.monotonic()
                if active >= 3 or (is_upload and uploading) or (is_ai and generating) or limited(all_operations, 120, now):
                    return busy()
                pool = request.app.state.sessions
                pool.reap()
                token = request.cookies.get(COOKIE)
                session = pool.items.get(token)
                if session is None:
                    if method != "GET" or path != "/api/documents":
                        return error("Demo session expired. Refresh the page to start a new one.", 409)
                    created = pool.create()
                    if created is None:
                        return busy()
                    token, session = created
                if session.active or limited(session.requests, 24, now):
                    return busy()
                if is_ai and limited(ai_requests, 8, now):
                    return busy()
                session.active = True
                session.last_seen = pool.clock()
                request.state.session = session
                active += 1
                tracked = True
                if is_upload:
                    uploading = True
                if is_ai:
                    generating = True
        try:
            response = await call_next(request)
        finally:
            if tracked:
                session.active = False
                session.last_seen = request.app.state.sessions.clock()
                active -= 1
                if is_upload:
                    uploading = False
                if is_ai:
                    generating = False
        if tracked:
            response.set_cookie(COOKIE, token, max_age=IDLE_SECONDS, httponly=True,
                                secure=os.getenv("DOCUMIND_COOKIE_SECURE", "1") != "0",
                                samesite="strict", path="/")
        response.headers["X-Content-Type-Options"] = "nosniff"
        if demo:
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
            )
            response.headers["Cache-Control"] = "no-store"
            response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def checked(request, q):
        if interactive and q.k > 10:
            raise HTTPException(400, "Public demo supports at most 10 sources per query.")
        try:
            return get_store(request).search(q.question,q.k,q.mode,q.document_ids)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/health")
    def health(request: Request):
        return {"status":"ok","embedding":request.app.state.store.embed.name, "public_demo":demo,
                "interactive_demo":interactive, "ai_enabled":interactive or (not demo and bool(os.getenv("OPENROUTER_API_KEY") and os.getenv("OPENROUTER_MODEL")))}

    @app.get("/api/documents")
    def list_docs(request: Request):
        return get_store(request).documents()

    if interactive:
        @app.post("/api/documents")
        async def public_upload(request: Request):
            if request.headers.get("content-type", "").split(";")[0] != "application/pdf":
                raise HTTPException(415, "Send a raw application/pdf body.")
            filename = unquote(request.headers.get("X-DocuMind-Filename", "document.pdf"))
            filename = filename.replace(chr(92), "/").split("/")[-1][:180] or "document.pdf"
            async def read_body():
                data = bytearray()
                async for part in request.stream():
                    if len(data) + len(part) > MAX_UPLOAD:
                        raise HTTPException(413, "PDF exceeds 2 MiB.")
                    data.extend(part)
                return bytes(data)
            try:
                data = await asyncio.wait_for(read_body(), timeout=20)
            except asyncio.TimeoutError as exc:
                raise HTTPException(408, "Upload timed out.") from exc
            try:
                return await run_in_threadpool(
                    get_store(request).ingest, filename, data,
                    chunk_reader=read_public_pdf, max_corpus=MAX_SESSION_CHUNKS,
                    max_documents=MAX_DOCUMENTS)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
    else:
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
        if not get_store(request).delete(docid):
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

        if interactive:
            key = request.headers.get("X-DocuMind-Key", "")
            model = "openrouter/free"
            fallback = None
            if not key:
                return degraded("Enter your own OpenRouter API key to generate an answer. Showing retrieved evidence.")
            if not re.fullmatch(r"sk-or-v1-[a-zA-Z0-9_-]{10,200}", key):
                return degraded("Invalid OpenRouter key format. Showing retrieved evidence.")
        elif demo:
            return degraded("Public demo: AI generation is disabled. Showing retrieved evidence.")
        if not key or not model:
            return degraded("AI is not configured. Showing retrieved evidence.")

        evidence = [(Chunk(h["filename"], h["page"], h["text"]),
                     h["cosine"] or 0) for h in hits]

        used_fallback = False
        try:
            answer = (generate_answer(q.question, evidence, key, model, public=True) if interactive
                      else generate_answer(q.question, evidence, key, model))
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
