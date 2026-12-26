"""Ephemeral per-browser document stores for the interactive public demo."""
from dataclasses import dataclass, field
from pathlib import Path
from collections import deque
import json
import secrets
import shutil
import subprocess
import sys
import time

from .public_pdf import MAX_UPLOAD, MAX_PAGES, MAX_TEXT
from .rag import Chunk, split_text
from .store import Store

MAX_SESSIONS = 16
IDLE_SECONDS = 20 * 60
MAX_DOCUMENTS = 4  # Includes the optional starter PDF.
MAX_PUBLIC_CHUNKS = 120
MAX_SESSION_CHUNKS = 250
COOKIE = "documind_session"


def read_public_pdf(filename, data):
    if len(data) > MAX_UPLOAD:
        raise ValueError("PDF exceeds 2 MiB.")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "documind.public_pdf"],
            input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=15, check=True,
        )
        pages = json.loads(result.stdout)
        if len(pages) > MAX_PAGES or sum(map(len, pages)) > MAX_TEXT:
            raise ValueError("Extraction limit")
        chunks = [Chunk(filename, i, text)
                  for i, page in enumerate(pages, 1)
                  for text in split_text(page)]
        if len(chunks) > MAX_PUBLIC_CHUNKS or any(len(c.text) > 4000 for c in chunks):
            raise ValueError("Chunk limit")
        return chunks
    except (subprocess.SubprocessError, OSError, ValueError, TypeError) as exc:
        raise ValueError("PDF could not be indexed within public limits (2 MiB, 30 pages, readable text; no encrypted PDFs).") from exc


@dataclass
class Session:
    store: Store
    last_seen: float
    active: bool = False
    requests: deque = field(default_factory=deque)


class Sessions:
    """Only the async middleware accesses the registry; one operation per store."""
    def __init__(self, root, embed, sample, clock=time.monotonic):
        self.root = Path(root)
        self.embed = embed
        self.sample = sample
        self.clock = clock
        self.items = {}

    def reap(self):
        now = self.clock()
        for token, session in list(self.items.items()):
            if not session.active and now - session.last_seen >= IDLE_SECONDS:
                shutil.rmtree(self.root / token)
                del self.items[token]

    def create(self):
        self.reap()
        if len(self.items) >= MAX_SESSIONS:
            return None
        token = secrets.token_urlsafe(32)
        try:
            store = Store(self.root / token / "index.db", self.embed)
            store.ingest(self.sample.name, self.sample.read_bytes())
        except Exception:
            shutil.rmtree(self.root / token, ignore_errors=True)
            raise
        session = Session(store, self.clock())
        self.items[token] = session
        return token, session
