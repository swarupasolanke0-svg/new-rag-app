"""New Rag app API.  Run:  uvicorn main:app --reload --port 8000"""
import json
import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()
import llm  # noqa: E402  (after load_dotenv)
from rag import store  # noqa: E402

MAX_UPLOAD_MB = 20
TOP_K = 5

app = FastAPI(title="New Rag app API")
origins = os.environ.get("CORS_ORIGINS", "http://localhost:4200").split(",")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in origins],
                   allow_methods=["*"], allow_headers=["*"])

SYSTEM = (
    "You answer questions using ONLY the numbered context passages provided. "
    "Cite the passages you used like [1] or [2][3]. "
    "If the context does not contain the answer, say you could not find it in the documents. "
    "Be concise."
)


class Turn(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    doc_ids: Optional[list[str]] = None      # restrict to selected documents
    history: list[Turn] = []                  # previous turns for follow-ups


@app.get("/api/health")
def health():
    return {"status": "ok", "model": llm.model_name(), "documents": len(store.docs)}


@app.get("/api/documents")
def list_documents():
    return store.all_docs()


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB)")
    try:
        return store.add(file.filename or "document", data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"Could not read file: {e}")


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    if not store.remove(doc_id):
        raise HTTPException(404, "Document not found")
    return {"deleted": doc_id}


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


@app.post("/api/ask")
def ask(req: AskRequest):
    if not store.docs:
        raise HTTPException(400, "Upload a document first.")
    hits = store.search(req.question, k=TOP_K, doc_ids=req.doc_ids)

    def gen():
        sources = [{"n": i + 1, "doc": h["doc"], "page": h["page"], "text": h["text"]}
                   for i, h in enumerate(hits)]
        yield _sse({"type": "sources", "sources": sources})
        if not hits:
            yield _sse({"type": "token", "content":
                        "I couldn't find anything relevant to that in the uploaded documents."})
            yield _sse({"type": "done"})
            return
        context = "\n\n".join(
            f"[{s['n']}] ({s['doc']}{', p.' + str(s['page']) if s['page'] else ''})\n{s['text']}"
            for s in sources)
        messages = [{"role": "system", "content": SYSTEM}]
        messages += [t.model_dump() for t in req.history[-6:] if t.role in ("user", "assistant")]
        messages.append({"role": "user",
                         "content": f"Context:\n{context}\n\nQuestion: {req.question}"})
        try:
            for tok in llm.stream_chat(messages):
                yield _sse({"type": "token", "content": tok})
            yield _sse({"type": "done"})
        except Exception as e:
            yield _sse({"type": "error", "detail": str(e)})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
