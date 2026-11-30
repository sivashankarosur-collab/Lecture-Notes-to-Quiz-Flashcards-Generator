"""
backend/main.py
───────────────
FastAPI server for the NLP Study Generator.

Endpoints
─────────
POST /api/generate
    Accepts  : text string OR file upload, num_items (int), mode (str)
    Returns  : {"flashcards": [...], "mcqs": [...]}

GET  /api/health
    Returns  : {"status": "ok", "models_loaded": bool}

Startup
───────
All heavy NLP models are loaded once via FastAPI's lifespan context manager
so every subsequent request is fast (no cold-start latency per request).
"""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Any, Annotated

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Local modules
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from backend.preprocessing import process_input
from backend.baselines import (
    tfidf_keyphrases,
    baseline_flashcards,
    build_baseline_mcqs,
)
from backend import nlp_engine

# ─────────────────────────────────────────────────────────────────────────────
# State
# ─────────────────────────────────────────────────────────────────────────────
_models_loaded: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan: load models once at startup
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _models_loaded
    print("=" * 60)
    print("  NLP Study Generator - loading models ...")
    print("=" * 60)
    try:
        nlp_engine.load_models()
        _models_loaded = True
        print("  [OK] All models ready. Server accepting requests.")
    except Exception as exc:
        print(f"  [ERROR] Model loading failed: {exc}")
        print("    Transformer mode will be unavailable.")
        _models_loaded = False
    yield
    # Teardown (nothing to do for in-process models)
    print("  Server shutting down.")


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="NLP Study Generator API",
    description=(
        "Converts lecture notes (text / PDF) into Flashcards and MCQ Quizzes "
        "using classical baselines and transformer-based NLP pipelines."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/health", tags=["Utility"])
async def health_check() -> dict[str, Any]:
    return {"status": "ok", "models_loaded": _models_loaded}


# ─────────────────────────────────────────────────────────────────────────────
# Main generation endpoint
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/generate", tags=["Generation"])
async def generate(
    text: Annotated[str | None, Form()] = None,
    file: Annotated[UploadFile | None, File()] = None,
    num_items: Annotated[int, Form()] = 10,
    mode: Annotated[str, Form()] = "transformer",
) -> JSONResponse:
    """
    Generate flashcards and MCQs from lecture notes.

    Parameters (multipart/form-data)
    ----------------------------------
    text      : Raw lecture-note text (mutually exclusive with *file*)
    file      : Uploaded .pdf or .txt file
    num_items : Requested number of flashcards / MCQs (minimum 1)
    mode      : "transformer" (KeyBERT + T5) or "baseline" (TF-IDF + rules)
    """

    # ── Input validation ──────────────────────────────────────────────────────
    if text is None and file is None:
        raise HTTPException(
            status_code=422,
            detail="Provide either 'text' (form field) or 'file' (upload).",
        )

    num_items = max(1, num_items)

    if mode not in ("transformer", "baseline"):
        raise HTTPException(
            status_code=422,
            detail="'mode' must be 'transformer' or 'baseline'.",
        )

    if mode == "transformer" and not _models_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "Transformer models failed to load at startup. "
                "Use mode='baseline' or restart the server."
            ),
        )

    # ── Read file bytes if provided ───────────────────────────────────────────
    file_bytes: bytes | None = None
    filename: str = "upload.txt"
    if file is not None:
        file_bytes = await file.read()
        filename   = file.filename or "upload.txt"

    # ── Preprocessing ─────────────────────────────────────────────────────────
    try:
        cleaned_text, sentences, paragraphs = process_input(
            text=text,
            file_bytes=file_bytes,
            filename=filename,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Preprocessing error: {exc}",
        )

    # Minimum viable content check
    if len(sentences) < 3:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Only {len(sentences)} sentence(s) extracted. "
                "Please provide more content (at least a short paragraph)."
            ),
        )

    # ── Generation ────────────────────────────────────────────────────────────
    try:
        if mode == "baseline":
            keyphrases = tfidf_keyphrases(sentences, top_n=num_items + 5)
            flashcards = baseline_flashcards(keyphrases, sentences, top_n=num_items)
            mcqs       = build_baseline_mcqs(sentences, keyphrases, top_n=num_items)
        else:  # transformer
            result     = nlp_engine.run_transformer_pipeline(
                cleaned_text=cleaned_text,
                sentences=sentences,
                paragraphs=paragraphs,
                num_items=num_items,
            )
            flashcards = result["flashcards"]
            mcqs       = result["mcqs"]
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Generation error ({mode} mode): {exc}",
        )

    summary_sentences = []
    seen_summary: set[str] = set()
    for sentence in sentences:
        normalized = " ".join(sentence.split())
        if normalized and normalized not in seen_summary:
            seen_summary.add(normalized)
            summary_sentences.append(normalized)
    return JSONResponse(
        content={
            "mode":       mode,
            "num_items":  num_items,
            "flashcards": flashcards,
            "mcqs":       mcqs,
            "summary": summary_sentences,
            "stats": {
                "sentences_extracted":  len(sentences),
                "paragraphs_extracted": len(paragraphs),
                "flashcards_generated": len(flashcards),
                "mcqs_generated":       len(mcqs),
            },
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# Dev entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,          # reload=True slows model loading; use False in prod
        log_level="info",
    )
