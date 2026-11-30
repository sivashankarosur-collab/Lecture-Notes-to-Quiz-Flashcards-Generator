"""
backend/nlp_engine.py
─────────────────────
Modern transformer & embedding pipeline:

  1. KeyBERT keyphrase extraction         (all-MiniLM-L6-v2)
  2. Flashcard generation                 (keyphrase + best sentence)
  3. Question generation                  (valhalla/t5-base-qg-hl)
  4. Semantic distractor selection        (SentenceTransformer + cosine similarity)
  5. Full MCQ assembly
"""

from __future__ import annotations

import random
import re
from typing import Any

import spacy
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ─────────────────────────────────────────────────────────────────────────────
# Module-level model holders (populated by load_models())
# ─────────────────────────────────────────────────────────────────────────────
_keybert_model:    KeyBERT | None                = None
_qg_tokenizer:     AutoTokenizer | None          = None
_qg_model:         AutoModelForSeq2SeqLM | None  = None
_sent_transformer: SentenceTransformer | None     = None
_spacy_nlp:        spacy.language.Language | None = None

# Constants
_DISTRACTOR_SIM_LOW  = 0.35   # too different → not plausible
_DISTRACTOR_SIM_HIGH = 0.80   # too similar → might be a synonym / near-answer
_QG_MAX_LEN          = 64     # max new tokens for T5 question output
_QG_INPUT_MAX_CHARS  = 512    # hard-cap model input length


# ═════════════════════════════════════════════════════════════════════════════
# Model loading  (called once from FastAPI lifespan)
# ═════════════════════════════════════════════════════════════════════════════

def load_models() -> None:
    """
    Load all heavyweight NLP models into module-level globals.
    Call this exactly once at application startup.
    """
    global _keybert_model, _qg_tokenizer, _qg_model, _sent_transformer, _spacy_nlp

    # 1. SentenceTransformer for KeyBERT + distractor encoding
    print("[nlp_engine] Loading SentenceTransformer (all-MiniLM-L6-v2)...")
    _sent_transformer = SentenceTransformer("all-MiniLM-L6-v2")

    # 2. KeyBERT  (re-uses the same ST model to avoid loading it twice)
    print("[nlp_engine] Wrapping KeyBERT...")
    _keybert_model = KeyBERT(model=_sent_transformer)

    # 3. T5 Question Generation — load tokenizer + model directly (Transformers v5)
    print("[nlp_engine] Loading valhalla/t5-base-qg-hl tokenizer...")
    _qg_tokenizer = AutoTokenizer.from_pretrained("valhalla/t5-base-qg-hl")
    print("[nlp_engine] Loading valhalla/t5-base-qg-hl model...")
    _qg_model = AutoModelForSeq2SeqLM.from_pretrained("valhalla/t5-base-qg-hl")
    _qg_model.eval()

    # 4. spaCy  (for noun-chunk mining)
    print("[nlp_engine] Loading spaCy en_core_web_sm...")
    try:
        _spacy_nlp = spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download as spacy_download
        spacy_download("en_core_web_sm")
        _spacy_nlp = spacy.load("en_core_web_sm")

    print("[nlp_engine] All models loaded.")


def _require_models() -> None:
    if _keybert_model is None or _qg_tokenizer is None or _qg_model is None or _sent_transformer is None:
        raise RuntimeError(
            "NLP models are not loaded. Call nlp_engine.load_models() first."
        )


# ═════════════════════════════════════════════════════════════════════════════
# 1. Keyphrase Extraction
# ═════════════════════════════════════════════════════════════════════════════

def extract_keyphrases(
    paragraphs: list[str],
    top_n: int = 15,
    keyphrase_ngram_range: tuple[int, int] = (1, 3),
    diversity: float = 0.6,
) -> list[str]:
    """
    Use KeyBERT with Maximal Marginal Relevance (MMR) to extract top-N
    diverse, semantically representative keyphrases from the document.

    Parameters
    ----------
    paragraphs            : list of paragraph strings
    top_n                 : total keyphrases to return
    keyphrase_ngram_range : n-gram range for candidates
    diversity             : MMR diversity parameter (0=max relevance, 1=max diversity)

    Returns
    -------
    De-duplicated list of keyphrase strings.
    """
    _require_models()
    full_text = " ".join(paragraphs)

    raw = _keybert_model.extract_keywords(  # type: ignore[union-attr]
        full_text,
        keyphrase_ngram_range=keyphrase_ngram_range,
        stop_words="english",
        use_mmr=True,
        diversity=diversity,
        top_n=top_n,
    )

    # raw is list[(phrase, score)]
    seen: set[str] = set()
    phrases: list[str] = []
    for phrase, _score in raw:
        pn = phrase.strip().lower()
        if pn not in seen and re.search(r"[a-zA-Z]", pn):
            seen.add(pn)
            phrases.append(phrase.strip())

    return phrases


# ═════════════════════════════════════════════════════════════════════════════
# 2. Flashcard Generation
# ═════════════════════════════════════════════════════════════════════════════

def _best_sentence_for_phrase(phrase: str, sentences: list[str]) -> str | None:
    """
    Find the sentence that best explains *phrase*.

    Priority:
      1. Sentence that CONTAINS the phrase (longest one with highest word count)
      2. Semantically nearest sentence via cosine similarity (fallback)
    """
    # Exact / substring match
    matching = [
        s for s in sentences
        if phrase.lower() in s.lower() and len(s.split()) >= 5
    ]
    if matching:
        # prefer the most informative (longest) containing sentence
        return max(matching, key=lambda s: len(s.split()))

    # Semantic fallback
    _require_models()
    phrase_emb = _sent_transformer.encode(phrase, convert_to_tensor=True)  # type: ignore[union-attr]
    sent_embs  = _sent_transformer.encode(sentences, convert_to_tensor=True)  # type: ignore[union-attr]
    sims = util.cos_sim(phrase_emb, sent_embs)[0]
    best_idx = int(sims.argmax())
    return sentences[best_idx] if sentences else None


def generate_flashcards(
    keyphrases: list[str],
    sentences: list[str],
    top_n: int = 10,
) -> list[dict[str, str]]:
    """
    Pair each keyphrase (Term) with its best explanatory sentence (Definition).

    Returns
    -------
    List of dicts: {term, definition}
    """
    flashcards: list[dict[str, str]] = []
    used_defs: set[str] = set()

    for phrase in keyphrases:
        if len(flashcards) >= top_n:
            break
        defn = _best_sentence_for_phrase(phrase, sentences)
        if defn and defn not in used_defs:
            used_defs.add(defn)
            flashcards.append({"term": phrase, "definition": defn})

    return flashcards


# ═════════════════════════════════════════════════════════════════════════════
# 3. Question Generation  (T5)
# ═════════════════════════════════════════════════════════════════════════════

def _highlight_input(context: str, answer: str) -> str:
    """
    Format the QG model input by surrounding the answer span with <hl> tokens.
    If answer not found verbatim, prepend it as a prefix.
    """
    pattern = re.compile(re.escape(answer), re.IGNORECASE)
    if pattern.search(context):
        highlighted = pattern.sub(f"<hl> {answer} <hl>", context, count=1)
    else:
        highlighted = f"<hl> {answer} <hl> {context}"

    # Truncate to model input limit
    return highlighted[:_QG_INPUT_MAX_CHARS]


def generate_questions(
    keyphrases: list[str],
    sentences: list[str],
    top_n: int = 10,
) -> list[dict[str, str]]:
    """
    Generate natural questions using valhalla/t5-base-qg-hl.

    For each keyphrase:
      1. Find the sentence that best contains / explains it
      2. Format: '<hl> answer <hl> context sentence'
      3. Run T5 to generate the question

    Returns
    -------
    List of dicts: {question, answer, context}
    """
    _require_models()
    results: list[dict[str, str]] = []
    seen_answers: set[str] = set()

    for phrase in keyphrases:
        if len(results) >= top_n:
            break
        if phrase.lower() in seen_answers:
            continue

        context = _best_sentence_for_phrase(phrase, sentences)
        if context is None:
            continue

        qg_input = _highlight_input(context, phrase)
        try:
            import torch
            inputs = _qg_tokenizer(
                qg_input,
                return_tensors="pt",
                max_length=_QG_INPUT_MAX_CHARS,
                truncation=True,
            )
            with torch.no_grad():
                output_ids = _qg_model.generate(
                    **inputs,
                    max_new_tokens=_QG_MAX_LEN,
                    num_beams=4,
                    early_stopping=True,
                )
            question = _qg_tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        except Exception:
            # Gracefully skip on inference error
            continue

        if question and len(question) > 5:
            seen_answers.add(phrase.lower())
            results.append({
                "question": question,
                "answer":   phrase,
                "context":  context,
            })

    return results


# ═════════════════════════════════════════════════════════════════════════════
# 4. Semantic Distractor Selection
# ═════════════════════════════════════════════════════════════════════════════

def _get_noun_chunks(sentences: list[str]) -> list[str]:
    """Extract all unique noun chunks from the document via spaCy."""
    if _spacy_nlp is None:
        return []
    chunks: list[str] = []
    seen: set[str] = set()
    for sent in sentences:
        doc = _spacy_nlp(sent)
        for chunk in doc.noun_chunks:
            ctext = chunk.text.strip()
            if ctext.lower() not in seen and len(ctext) >= 2:
                seen.add(ctext.lower())
                chunks.append(ctext)
    return chunks


def semantic_distractors(
    answer: str,
    sentences: list[str],
    n: int = 3,
    sim_low: float = _DISTRACTOR_SIM_LOW,
    sim_high: float = _DISTRACTOR_SIM_HIGH,
) -> list[str]:
    """
    Select *n* semantically plausible distractors using cosine similarity.

    Candidates are noun chunks from the document encoded with MiniLM.
    Only chunks with similarity in [sim_low, sim_high] to the answer are
    kept, ensuring they are plausible (not too dissimilar) but not answers
    themselves (not too similar).

    Returns
    -------
    List of distractor strings (may be < n if corpus is small).
    """
    _require_models()
    answer_lower = answer.lower()

    candidates = _get_noun_chunks(sentences)
    # Remove exact / substring matches to the answer
    candidates = [
        c for c in candidates
        if c.lower() != answer_lower
        and answer_lower not in c.lower()
        and c.lower() not in answer_lower
    ]

    if not candidates:
        return []

    answer_emb = _sent_transformer.encode(answer, convert_to_tensor=True)  # type: ignore[union-attr]
    cand_embs  = _sent_transformer.encode(candidates, convert_to_tensor=True)  # type: ignore[union-attr]
    sims       = util.cos_sim(answer_emb, cand_embs)[0].tolist()

    # Filter by sweet-spot similarity window
    scored = [
        (cand, sim)
        for cand, sim in zip(candidates, sims)
        if sim_low <= sim <= sim_high
    ]
    # Sort descending by similarity (most plausible first)
    scored.sort(key=lambda x: x[1], reverse=True)

    distractors = [c for c, _ in scored[:n]]

    # Pad with random candidates if window too sparse
    if len(distractors) < n:
        extras = [c for c in candidates if c not in distractors]
        random.shuffle(extras)
        distractors += extras[: n - len(distractors)]

    return distractors[:n]


# ═════════════════════════════════════════════════════════════════════════════
# 5. Full MCQ Assembly
# ═════════════════════════════════════════════════════════════════════════════

def build_mcqs(
    qa_pairs: list[dict[str, str]],
    sentences: list[str],
) -> list[dict[str, Any]]:
    """
    Attach 3 semantic distractors to each QA pair and shuffle options.

    Parameters
    ----------
    qa_pairs  : output from generate_questions()
    sentences : all document sentences (for distractor mining)

    Returns
    -------
    List of dicts:
      {question, options (list of 4 shuffled), correct_answer, context}
    """
    mcqs: list[dict[str, Any]] = []

    for qa in qa_pairs:
        answer      = qa["answer"]
        question    = qa["question"]
        context     = qa["context"]

        distractors = semantic_distractors(answer, sentences, n=3)

        # Ensure we always have exactly 3 distractors
        while len(distractors) < 3:
            distractors.append("None of the above")

        options = [answer] + distractors[:3]
        random.shuffle(options)

        mcqs.append({
            "question":       question,
            "options":        options,
            "correct_answer": answer,
            "context":        context,
        })

    return mcqs


# ═════════════════════════════════════════════════════════════════════════════
# 6. Top-Level Convenience Function
# ═════════════════════════════════════════════════════════════════════════════

def run_transformer_pipeline(
    cleaned_text: str,
    sentences: list[str],
    paragraphs: list[str],
    num_items: int = 10,
) -> dict[str, list[Any]]:
    """
    Full transformer pipeline: keyphrases → flashcards + questions → MCQs.

    Parameters
    ----------
    cleaned_text : full cleaned document text
    sentences    : list of sentences
    paragraphs   : list of paragraph blocks
    num_items    : target number of flashcards AND MCQs

    Returns
    -------
    {"flashcards": [...], "mcqs": [...]}
    """
    _require_models()

    keyphrases = extract_keyphrases(paragraphs, top_n=num_items + 5)
    flashcards = generate_flashcards(keyphrases, sentences, top_n=num_items)
    qa_pairs   = generate_questions(keyphrases, sentences, top_n=num_items)
    mcqs       = build_mcqs(qa_pairs, sentences)

    return {"flashcards": flashcards, "mcqs": mcqs}
