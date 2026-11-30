"""
backend/preprocessing.py
─────────────────────────
Text & PDF ingestion, noise cleaning, and sentence chunking.

Supported inputs:
  • Raw text strings
  • Uploaded .txt  files  (bytes)
  • Uploaded .pdf  files  (bytes)
"""

from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path
from typing import Union

import nltk
import spacy

# ── Lazy NLTK resource download ───────────────────────────────────────────────
for _resource in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.data.find(f"tokenizers/{_resource}" if "punkt" in _resource else f"corpora/{_resource}")
    except LookupError:
        nltk.download(_resource, quiet=True)

# ── spaCy model (loaded once at module level) ─────────────────────────────────
_nlp: spacy.language.Language | None = None


def _get_nlp() -> spacy.language.Language:
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
            _nlp.enable_pipe("senter")          # lightweight sentence segmenter
        except OSError:
            # Fallback: download model if missing
            from spacy.cli import download as spacy_download
            spacy_download("en_core_web_sm")
            _nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
            _nlp.enable_pipe("senter")
    return _nlp


# ─────────────────────────────────────────────────────────────────────────────
# Extraction helpers
# ─────────────────────────────────────────────────────────────────────────────

def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """
    Given raw bytes and a filename, extract and return plain text.
    Supports .pdf and .txt (UTF-8 / latin-1 fallback).
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(file_bytes)
    elif suffix == ".txt":
        return _extract_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Upload a .pdf or .txt file.")


def _extract_pdf(data: bytes) -> str:
    """Extract text from PDF bytes using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError("pypdf is required for PDF extraction. Run: pip install pypdf") from e

    reader = PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        pages.append(txt)
    return "\n".join(pages)


def _extract_txt(data: bytes) -> str:
    """Decode text bytes trying UTF-8 then latin-1."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


# ─────────────────────────────────────────────────────────────────────────────
# Cleaning
# ─────────────────────────────────────────────────────────────────────────────

_PAGE_NUM_RE = re.compile(r"(?m)^\s*\d+\s*$")           # lone digits (page numbers)
_HEADER_RE   = re.compile(r"(?m)^(.+?)\n\1$")           # doubled-line headers
_BROKEN_WRAP = re.compile(r"(?<![.!?])\n(?=[a-z])")     # mid-sentence line breaks
_MULTI_NL    = re.compile(r"\n{3,}")                     # 3+ blank lines → 2
_MULTI_SP    = re.compile(r"[ \t]{2,}")                  # multiple spaces/tabs
_SPECIAL_CH  = re.compile(r"[^\x20-\x7E\n]")            # non-printable ASCII
_BULLET      = re.compile(r"(?m)^\s*[•·▪▸\-–—]\s*")     # bullet symbols


def clean_text(raw: str) -> str:
    """
    Apply a layered cleaning pipeline to raw extracted text:
      1. Unicode normalisation (NFKC)
      2. Remove non-printable characters
      3. Strip page numbers
      4. Repair broken line wraps inside sentences
      5. Collapse bullets → comma-free prose  (keep the content)
      6. Squash redundant whitespace
    Returns a single cleaned string ready for sentence splitting.
    """
    # 1. Unicode normalise
    text = unicodedata.normalize("NFKC", raw)

    # 2. Remove truly non-printable chars (keep newlines)
    text = re.sub(r"[^\S\n]+", " ", text)          # collapse horizontal whitespace
    text = _SPECIAL_CH.sub(" ", text)

    # 3. Page numbers
    text = _PAGE_NUM_RE.sub("", text)

    # 4. Repair broken line wraps (lowercase continuation)
    text = _BROKEN_WRAP.sub(" ", text)

    # 5. Bullet markers → space (preserve the text that follows)
    text = _BULLET.sub("", text)

    # 6. Collapse blank lines & trailing spaces
    text = _MULTI_NL.sub("\n\n", text)
    text = _MULTI_SP.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = text.strip()

    return text


# ─────────────────────────────────────────────────────────────────────────────
# Sentence & paragraph chunking
# ─────────────────────────────────────────────────────────────────────────────

_MIN_SENT_WORDS = 5    # ignore tiny fragments
_MAX_SENT_CHARS = 512  # hard-cap for transformer tokeniser limits


def split_sentences(text: str, use_spacy: bool = True) -> list[str]:
    """
    Split *clean* text into a list of meaningful sentences.
    Falls back to NLTK punkt if spaCy is unavailable.
    """
    if use_spacy:
        try:
            nlp = _get_nlp()
            # spaCy senter works on max ~1 M chars; chunk if needed
            sentences: list[str] = []
            for para in text.split("\n\n"):
                para = para.strip()
                if not para:
                    continue
                doc = nlp(para[:100_000])   # safety cap
                for sent in doc.sents:
                    s = sent.text.strip()
                    if _is_valid_sentence(s):
                        sentences.append(s[:_MAX_SENT_CHARS])
            return sentences
        except Exception:
            pass  # fall through to NLTK

    # NLTK fallback
    from nltk.tokenize import sent_tokenize
    raw_sents = sent_tokenize(text)
    return [s.strip()[:_MAX_SENT_CHARS] for s in raw_sents if _is_valid_sentence(s)]


def _is_valid_sentence(s: str) -> bool:
    """Return True if sentence has enough words and is not just numbers/symbols."""
    words = s.split()
    if len(words) < _MIN_SENT_WORDS:
        return False
    alpha = sum(1 for w in words if re.search(r"[a-zA-Z]", w))
    return alpha >= 3


def get_paragraphs(text: str, min_words: int = 20) -> list[str]:
    """
    Split text into paragraph blocks (double-newline delimited).
    Filters out blocks shorter than *min_words*.
    """
    blocks = [b.strip() for b in text.split("\n\n")]
    return [b for b in blocks if len(b.split()) >= min_words]


# ─────────────────────────────────────────────────────────────────────────────
# Public convenience wrapper
# ─────────────────────────────────────────────────────────────────────────────

def process_input(
    text: str | None = None,
    file_bytes: bytes | None = None,
    filename: str = "upload.txt",
) -> tuple[str, list[str], list[str]]:
    """
    Master preprocessing entry-point.

    Parameters
    ----------
    text        : raw text string (mutually exclusive with file_bytes)
    file_bytes  : raw bytes of an uploaded file
    filename    : original filename (used to detect .pdf vs .txt)

    Returns
    -------
    clean_text  : cleaned full-document string
    sentences   : list of valid sentences
    paragraphs  : list of paragraph blocks (for keyphrase extraction)
    """
    if file_bytes is not None:
        raw = extract_text_from_bytes(file_bytes, filename)
    elif text is not None:
        raw = text
    else:
        raise ValueError("Provide either `text` or `file_bytes`.")

    if not raw.strip():
        raise ValueError("Extracted text is empty. Check your input file.")

    cleaned    = clean_text(raw)
    sentences  = split_sentences(cleaned)
    paragraphs = get_paragraphs(cleaned)

    if len(sentences) < 2:
        raise ValueError(
            "Could not extract enough sentences (< 2). "
            "Please provide more content."
        )

    return cleaned, sentences, paragraphs
