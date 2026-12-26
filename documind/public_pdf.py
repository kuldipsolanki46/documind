"""Bounded PDF text extraction for the public demo (Linux worker process)."""
import json
import sys

MAX_UPLOAD = 2 * 1024 * 1024
MAX_PAGES = 30
MAX_TEXT = 120_000
MAX_PAGE_TEXT = 40_000


def main():
    # Fail closed if resource limits cannot be configured. This is not a sandbox.
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 ** 2, 256 * 1024 ** 2))
    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
    import pymupdf as fitz
    data = sys.stdin.buffer.read(MAX_UPLOAD + 1)
    if not data.startswith(b"%PDF-") or len(data) > MAX_UPLOAD:
        raise ValueError("Invalid PDF")
    pages = []
    total = 0
    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass or not 1 <= len(doc) <= MAX_PAGES:
            raise ValueError("Encrypted or oversized PDF")
        for page in doc:
            text = page.get_text(sort=True)
            total += len(text)
            if len(text) > MAX_PAGE_TEXT or total > MAX_TEXT:
                raise ValueError("Too much extracted text")
            pages.append(text)
    # ASCII escaping makes the maximum output size predictable.
    sys.stdout.write(json.dumps(pages, ensure_ascii=True))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Never log visitor document contents or parser errors.
        sys.exit(1)
