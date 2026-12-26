"""Persistent SQLite corpus and exact dense + BM25 retrieval."""
import hashlib
import sqlite3
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from .embeddings import tokens
from .rag import read_pdf, normalize

MAX_BYTES = 20 * 1024 * 1024
MAX_CHUNKS = 2000
MAX_CORPUS = 10000

class Store:
    def __init__(self, path, embed):
        self.path = str(path)
        self.embed = embed
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS documents(
              id INTEGER PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT UNIQUE NOT NULL,
              chunk_count INTEGER NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS chunks(
              id INTEGER PRIMARY KEY, document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
              page INTEGER NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL);
            CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS lexical USING fts5(text, chunk_id UNINDEXED);
            """)
            db.execute("INSERT OR IGNORE INTO meta VALUES('embedding', ?)", (embed.name,))
            if db.execute("SELECT value FROM meta WHERE key='embedding'").fetchone()[0] != embed.name:
                raise ValueError("Embedding backend differs from saved index. Choose a new database path.")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def documents(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT id,filename,chunk_count,created_at FROM documents ORDER BY id DESC")]

    def ingest(self, filename, data, *, chunk_reader=read_pdf, max_corpus=MAX_CORPUS, max_documents=None):
        if not data or len(data) > MAX_BYTES:
            raise ValueError("PDF must be nonempty and at most 20 MiB.")
        if not data.startswith(b"%PDF-"):
            raise ValueError("Expected a PDF file.")
        digest = hashlib.sha256(data).hexdigest()
        with self.connect() as db:
            old = db.execute("SELECT id,filename,chunk_count FROM documents WHERE sha256=?", (digest,)).fetchone()
            if old:
                return dict(old) | {"duplicate": True}
        try:
            chunks = chunk_reader(filename, data)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Cannot read this PDF. Check encryption or corruption.") from exc
        if not chunks or len(chunks) > MAX_CHUNKS:
            raise ValueError("PDF must contain 1–2,000 readable chunks; OCR is not supported.")
        vecs = normalize(self.embed([c.text for c in chunks]))
        if len(vecs) != len(chunks):
            raise ValueError("Embedding count mismatch.")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT id,filename,chunk_count FROM documents WHERE sha256=?", (digest,)).fetchone()
            if old:
                return dict(old) | {"duplicate": True}
            if db.execute("SELECT count(*) FROM chunks").fetchone()[0] + len(chunks) > max_corpus:
                raise ValueError("Corpus limit reached. Delete some documents.")
            if max_documents is not None and db.execute("SELECT count(*) FROM documents").fetchone()[0] >= max_documents:
                raise ValueError("Document limit reached. Delete a document first.")
            docid = db.execute("INSERT INTO documents(filename,sha256,chunk_count) VALUES(?,?,?)",
                               (filename, digest, len(chunks))).lastrowid
            for c, vector in zip(chunks, vecs):
                cid = db.execute("INSERT INTO chunks(document_id,page,text,vector) VALUES(?,?,?,?)",
                                 (docid,c.page,c.text,vector.astype("<f4").tobytes())).lastrowid
                db.execute("INSERT INTO lexical(rowid,text,chunk_id) VALUES(?,?,?)", (cid,c.text,cid))
        return {"id": docid, "filename": filename, "chunk_count": len(chunks), "duplicate": False}

    def delete(self, docid):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM lexical WHERE rowid IN (SELECT id FROM chunks WHERE document_id=?)", (docid,))
            return bool(db.execute("DELETE FROM documents WHERE id=?", (docid,)).rowcount)

    def search(self, question, k=5, mode="hybrid", doc_ids=None):
        if not question.strip() or not 1 <= k <= 20 or mode not in {"hybrid","dense","keyword"}:
            raise ValueError("Invalid query, top-k or retrieval mode.")
        scope = "" if not doc_ids else " WHERE c.document_id IN ("+",".join("?" for _ in doc_ids)+")"
        args = list(doc_ids or [])
        with self.connect() as db:
            db.execute("BEGIN")
            rows = list(db.execute("SELECT c.*,d.filename FROM chunks c JOIN documents d ON d.id=c.document_id"+scope+" ORDER BY c.id", args))
            if not rows:
                return []
            # FTS syntax is generated from tokens; raw query syntax is never passed.
            terms = list(dict.fromkeys(tokens(question)))[:32]
            lexical = []
            if terms and mode != "dense":
                match = " OR ".join('"'+t+'"' for t in terms)
                # Scope filtering is part of the SQL query, before limiting results.
                sql = "SELECT c.id FROM lexical JOIN chunks c ON c.id=lexical.rowid WHERE lexical MATCH ?"
                if doc_ids:
                    sql += " AND c.document_id IN ("+",".join("?" for _ in doc_ids)+")"
                lexical = [r[0] for r in db.execute(sql+" ORDER BY bm25(lexical), c.id LIMIT 100", [match]+args)]
        dense = []
        scores = {}
        if mode != "keyword":
            matrix = np.stack([np.frombuffer(r["vector"], dtype="<f4") for r in rows])
            query = normalize(self.embed([question]))[0]
            sims = matrix @ query
            order = np.argsort(-sims, kind="stable")[:100]
            dense = [rows[i]["id"] for i in order]
            scores = {rows[i]["id"]: float(sims[i]) for i in order}
        fused = {}
        # Reciprocal rank fusion does not compare incompatible raw score scales.
        for ranking in [dense, lexical]:
            for rank, cid in enumerate(ranking, 1):
                fused[cid] = fused.get(cid, 0) + 1/(60+rank)
        ids = dense if mode == "dense" else lexical if mode == "keyword" else sorted(fused, key=lambda cid: (-fused[cid], cid))
        by_id = {r["id"]:r for r in rows}
        return [{"chunk_id": cid, "document_id": by_id[cid]["document_id"], "filename": by_id[cid]["filename"],
                 "page": by_id[cid]["page"], "text": by_id[cid]["text"], "cosine": scores.get(cid),
                 "rrf_score": fused[cid] if mode=="hybrid" else None} for cid in ids[:k]]
