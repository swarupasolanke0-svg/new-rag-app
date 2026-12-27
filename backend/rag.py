"""Document ingestion + BM25 retrieval. Pure Python, no vector DB needed."""
from __future__ import annotations
import io
import json
import math
import os
import re
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", Path(__file__).parent / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
STORE_FILE = DATA_DIR / "store.json"

CHUNK_WORDS = 180
CHUNK_OVERLAP = 40
SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".csv", ".json", ".log"}

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of and or to in on for is are was were be by with as at it this that from "
            "what which who how do does did can i you we they he she not".split())


def tokenize(text: str) -> list[str]:
    return [w for w in _TOKEN.findall(text.lower()) if w not in _STOP]


# ---------- extraction ----------
def extract_segments(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return [(page_number_or_None, text), ...]"""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        segs = [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    elif ext == ".docx":
        import docx
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        segs = [(None, "\n".join(parts))]
    elif ext in SUPPORTED:
        segs = [(None, data.decode("utf-8", errors="replace"))]
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")
    segs = [(pg, t) for pg, t in segs if t.strip()]
    if not segs:
        raise ValueError("No extractable text found (is this a scanned/image-only PDF?)")
    return segs


def chunk_text(text: str) -> list[str]:
    words = text.split()
    step = CHUNK_WORDS - CHUNK_OVERLAP
    out = []
    for i in range(0, len(words), step):
        piece = words[i:i + CHUNK_WORDS]
        if piece:
            out.append(" ".join(piece))
        if i + CHUNK_WORDS >= len(words):
            break
    return out


# ---------- store + BM25 ----------
class Store:
    K1, B = 1.5, 0.75

    def __init__(self):
        self._lock = threading.Lock()
        self.docs: dict[str, dict] = {}
        if STORE_FILE.exists():
            try:
                self.docs = json.loads(STORE_FILE.read_text(encoding="utf-8"))
            except Exception:
                self.docs = {}
        self._rebuild()

    def _save(self):
        STORE_FILE.write_text(json.dumps(self.docs), encoding="utf-8")

    def _rebuild(self):
        self._chunks = []  # (doc_id, chunk_dict, token_counter, length)
        df = Counter()
        for d in self.docs.values():
            for c in d["chunks"]:
                toks = tokenize(c["text"])
                tf = Counter(toks)
                self._chunks.append((d["id"], d["name"], c, tf, len(toks)))
                df.update(tf.keys())
        self._df = df
        n = len(self._chunks)
        self._avg = (sum(x[4] for x in self._chunks) / n) if n else 0.0

    def add(self, filename: str, data: bytes) -> dict:
        chunks = []
        for page, text in extract_segments(filename, data):
            for piece in chunk_text(text):
                chunks.append({"text": piece, "page": page})
        doc = {
            "id": uuid.uuid4().hex[:12],
            "name": filename,
            "added": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "chunks": chunks,
        }
        with self._lock:
            self.docs[doc["id"]] = doc
            self._save()
            self._rebuild()
        return self.summary(doc)

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.docs:
                return False
            del self.docs[doc_id]
            self._save()
            self._rebuild()
            return True

    @staticmethod
    def summary(d: dict) -> dict:
        return {"id": d["id"], "name": d["name"], "added": d["added"], "chunks": len(d["chunks"])}

    def all_docs(self) -> list[dict]:
        return [self.summary(d) for d in self.docs.values()]

    def search(self, query: str, k: int = 5, doc_ids: list[str] | None = None) -> list[dict]:
        q = tokenize(query)
        n = len(self._chunks)
        if not q or not n:
            return []
        scored = []
        for doc_id, name, c, tf, ln in self._chunks:
            if doc_ids and doc_id not in doc_ids:
                continue
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if not f:
                    continue
                df = self._df[t]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                s += idf * f * (self.K1 + 1) / (f + self.K1 * (1 - self.B + self.B * ln / (self._avg or 1)))
            if s > 0:
                scored.append((s, doc_id, name, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"doc_id": d, "doc": nm, "page": c["page"], "text": c["text"], "score": round(s, 3)}
                for s, d, nm, c in scored[:k]]


store = Store()
