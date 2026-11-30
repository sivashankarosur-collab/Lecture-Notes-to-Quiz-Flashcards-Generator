"""
backend/baselines.py
────────────────────
Classical NLP baselines for academic rubric comparison:

  1. TF-IDF Keyphrase Extractor  (scikit-learn)
  2. Rule-Based Question Generator  (spaCy NER + POS)
  3. Random Distractor Selector  (spaCy noun chunks)
"""

from __future__ import annotations

import random
import re
from typing import Any

import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

# ── Shared spaCy model ────────────────────────────────────────────────────────
_nlp: spacy.language.Language | None = None


def _get_nlp() -> spacy.language.Language:
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            from spacy.cli import download as spacy_download
            spacy_download("en_core_web_sm")
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


# ═════════════════════════════════════════════════════════════════════════════
# 1. TF-IDF Keyphrase Extractor
# ═════════════════════════════════════════════════════════════════════════════

def tfidf_keyphrases(
    sentences: list[str],
    top_n: int = 10,
    ngram_range: tuple[int, int] = (1, 3),
    max_df: float = 0.85,
    min_df: int = 1,
) -> list[str]:
    """
    Extract the top-N keyphrases from a corpus of sentences using TF-IDF.

    Parameters
    ----------
    sentences   : list of preprocessed sentences
    top_n       : number of keyphrases to return
    ngram_range : min/max n-gram size for TF-IDF
    max_df      : ignore terms appearing in > this fraction of docs
    min_df      : ignore terms appearing in < this many docs

    Returns
    -------
    List of keyphrase strings ranked by mean TF-IDF score.
    """
    if not sentences:
        return []

    vec = TfidfVectorizer(
        ngram_range=ngram_range,
        stop_words="english",
        max_df=max_df,
        min_df=min_df,
        sublinear_tf=True,
    )
    try:
        tfidf_matrix = vec.fit_transform(sentences)
    except ValueError:
        # Empty vocabulary after stop-word removal
        return []

    feature_names: list[str] = vec.get_feature_names_out().tolist()

    # Mean TF-IDF score across all sentences
    mean_scores = tfidf_matrix.mean(axis=0).A1   # shape: (n_features,)

    # Rank and return
    ranked_indices = mean_scores.argsort()[::-1]
    keyphrases: list[str] = []
    for idx in ranked_indices:
        phrase = feature_names[idx]
        # Filter: at least one alphabetic token
        if re.search(r"[a-zA-Z]", phrase):
            keyphrases.append(phrase)
        if len(keyphrases) >= top_n:
            break

    return keyphrases


# ═════════════════════════════════════════════════════════════════════════════
# 2. Rule-Based Question Generator
# ═════════════════════════════════════════════════════════════════════════════

# Mapping from spaCy NER label → question word
_NER_QW: dict[str, str] = {
    "PERSON":   "Who",
    "ORG":      "What organisation",
    "GPE":      "Where",
    "LOC":      "Where",
    "DATE":     "When",
    "TIME":     "When",
    "MONEY":    "How much",
    "QUANTITY": "How many",
    "ORDINAL":  "Which",
    "CARDINAL": "How many",
    "EVENT":    "What event",
    "WORK_OF_ART": "What",
    "LAW":      "What",
    "LANGUAGE": "What language",
    "PRODUCT":  "What",
    "FAC":      "Where",
    "NORP":     "Who",
}

_SUBJ_DEPS = {"nsubj", "nsubjpass", "csubj"}
_AUX_DEPS  = {"aux", "auxpass"}


def _entity_to_question(sent_text: str, ent_text: str, q_word: str) -> str | None:
    """
    Build a natural question by replacing a named entity with a question word.
    Example:  "Newton discovered gravity in 1687."
              → "When did Newton discover gravity?"
    """
    # Simple substitution: replace entity mention, then restructure
    pattern = re.compile(re.escape(ent_text), re.IGNORECASE)
    if not pattern.search(sent_text):
        return None

    # Replace entity, clean up artifacts
    q_body = pattern.sub("____", sent_text, count=1).strip()
    # Remove trailing period then reattach question mark
    q_body = q_body.rstrip(".!?,;:")
    # Build question
    question = f"{q_word} {q_body}?"
    # Capitalise first letter
    question = question[0].upper() + question[1:]
    return question


def _noun_chunk_to_question(sent_text: str, chunk_text: str) -> str | None:
    """Fallback: replace a noun-chunk with 'What'."""
    pattern = re.compile(r"\b" + re.escape(chunk_text) + r"\b", re.IGNORECASE)
    if not pattern.search(sent_text):
        return None
    q_body = pattern.sub("____", sent_text, count=1).strip().rstrip(".!?,;:")
    question = f"What {q_body}?"
    return question[0].upper() + question[1:]


def rule_based_qg(
    sentences: list[str],
    keyphrases: list[str],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """
    Generate MCQ-style questions using spaCy NER + POS heuristics.

    Strategy (in priority order):
      1. Named entity found in sentence  → use NER-mapped question word
      2. Noun chunk matching a TF-IDF keyphrase  → 'What …?'
      3. First noun chunk in sentence  → 'What …?' (last resort)

    Returns
    -------
    List of dicts: {question, answer, context}
    """
    nlp = _get_nlp()
    results: list[dict[str, Any]] = []
    seen_answers: set[str] = set()
    kp_set = {kp.lower() for kp in keyphrases}

    for sent in sentences:
        if len(results) >= top_n:
            break

        sent = sent.strip()
        if len(sent.split()) < 6:
            continue

        doc = nlp(sent)

        # ── Strategy 1: NER-based ────────────────────────────────────────────
        generated = False
        for ent in doc.ents:
            q_word = _NER_QW.get(ent.label_)
            if q_word is None:
                continue
            answer = ent.text.strip()
            if answer.lower() in seen_answers or len(answer) < 2:
                continue
            q = _entity_to_question(sent, answer, q_word)
            if q and "____" in q:
                seen_answers.add(answer.lower())
                results.append({"question": q, "answer": answer, "context": sent})
                generated = True
                break

        if generated or len(results) >= top_n:
            continue

        # ── Strategy 2: Keyphrase noun-chunk ────────────────────────────────
        for chunk in doc.noun_chunks:
            chunk_text = chunk.text.strip()
            if chunk_text.lower() not in kp_set:
                continue
            if chunk_text.lower() in seen_answers or len(chunk_text) < 3:
                continue
            q = _noun_chunk_to_question(sent, chunk_text)
            if q and "____" in q:
                seen_answers.add(chunk_text.lower())
                results.append({"question": q, "answer": chunk_text, "context": sent})
                generated = True
                break

        if generated or len(results) >= top_n:
            continue

        # ── Strategy 3: First noun chunk fallback ────────────────────────────
        for chunk in doc.noun_chunks:
            chunk_text = chunk.text.strip()
            if chunk_text.lower() in seen_answers or len(chunk_text) < 3:
                continue
            q = _noun_chunk_to_question(sent, chunk_text)
            if q and "____" in q:
                seen_answers.add(chunk_text.lower())
                results.append({"question": q, "answer": chunk_text, "context": sent})
                break

    return results[:top_n]


# ═════════════════════════════════════════════════════════════════════════════
# 3. Flashcard Generator  (Baseline)
# ═════════════════════════════════════════════════════════════════════════════

def baseline_flashcards(
    keyphrases: list[str],
    sentences: list[str],
    top_n: int = 10,
) -> list[dict[str, str]]:
    """
    Pair each TF-IDF keyphrase with the sentence that best explains it.
    Uses simple substring matching; the first sentence containing the
    keyphrase (case-insensitive) is selected as the definition.

    Returns
    -------
    List of dicts: {term, definition}
    """
    flashcards: list[dict[str, str]] = []
    used_sents: set[str] = set()

    for phrase in keyphrases:
        if len(flashcards) >= top_n:
            break
        phrase_lower = phrase.lower()
        for sent in sentences:
            if sent in used_sents:
                continue
            if phrase_lower in sent.lower():
                used_sents.add(sent)
                flashcards.append({"term": phrase, "definition": sent.strip()})
                break

    return flashcards


# ═════════════════════════════════════════════════════════════════════════════
# 4. Random Distractor Selector
# ═════════════════════════════════════════════════════════════════════════════

def random_distractors(
    answer: str,
    sentences: list[str],
    n: int = 3,
    seed: int | None = None,
) -> list[str]:
    """
    Select *n* random noun phrases from the document as distractors.
    Excludes phrases that are substring-identical (case-insensitive) to the
    correct answer.

    Parameters
    ----------
    answer    : correct answer to exclude
    sentences : list of sentences to mine for noun chunks
    n         : number of distractors to return
    seed      : optional random seed for reproducibility

    Returns
    -------
    List of distractor strings (may be < n if corpus is small).
    """
    nlp = _get_nlp()
    answer_lower = answer.lower()

    candidates: list[str] = []
    for sent in sentences:
        doc = nlp(sent)
        for chunk in doc.noun_chunks:
            ctext = chunk.text.strip()
            if (
                len(ctext) >= 2
                and ctext.lower() != answer_lower
                and answer_lower not in ctext.lower()
                and ctext.lower() not in answer_lower
            ):
                candidates.append(ctext)

    # De-duplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        if c.lower() not in seen:
            seen.add(c.lower())
            unique.append(c)

    if seed is not None:
        random.seed(seed)
    random.shuffle(unique)
    return unique[:n]


# ═════════════════════════════════════════════════════════════════════════════
# 5. Assembled Baseline MCQ Builder
# ═════════════════════════════════════════════════════════════════════════════

def build_baseline_mcqs(
    sentences: list[str],
    keyphrases: list[str],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """
    Combine rule-based QG + random distractors into MCQ dicts.

    Returns
    -------
    List of dicts:
      {question, options (list of 4 shuffled), correct_answer, context}
    """
    raw_qas = rule_based_qg(sentences, keyphrases, top_n=top_n)
    mcqs: list[dict[str, Any]] = []

    for qa in raw_qas:
        answer   = qa["answer"]
        question = qa["question"]
        context  = qa["context"]

        distractors = random_distractors(answer, sentences, n=3)

        # Pad if not enough distractors
        while len(distractors) < 3:
            distractors.append("None of the above")

        options = [answer] + distractors[:3]
        random.shuffle(options)

        mcqs.append({
            "question":      question,
            "options":       options,
            "correct_answer": answer,
            "context":       context,
        })

    return mcqs
