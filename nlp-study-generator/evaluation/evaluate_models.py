"""
evaluation/evaluate_models.py
──────────────────────────────
Quantitative evaluation of both pipelines on a small sample from the
SciQ dataset (open-access science MCQ benchmark).

Metrics computed
────────────────
  • ROUGE-L F1       : question-level n-gram recall vs reference
  • BLEU-4           : n-gram precision for generated questions
  • Precision@K      : fraction of extracted keyphrases that appear
                       in the reference answer set  (K = num keyphrases)

Usage
─────
    cd nlp-study-generator
    python evaluation/evaluate_models.py [--n_samples 50]

Output
──────
  • Pretty comparison table printed to stdout
  • Results saved to evaluation/results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# ── Make backend importable ───────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nltk
import pandas as pd
from datasets import load_dataset
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer

# ── NLTK ──────────────────────────────────────────────────────────────────────
for _res in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.data.find(f"tokenizers/{_res}" if "punkt" in _res else f"corpora/{_res}")
    except LookupError:
        nltk.download(_res, quiet=True)

from backend.preprocessing import process_input
from backend.baselines import (
    tfidf_keyphrases,
    baseline_flashcards,
    build_baseline_mcqs,
)
import backend.nlp_engine as nlp_engine


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers
# ─────────────────────────────────────────────────────────────────────────────

_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
_smooth = SmoothingFunction().method1


def rouge_l(hyp: str, ref: str) -> float:
    """ROUGE-L F1 between hypothesis and reference strings."""
    score = _rouge.score(ref, hyp)
    return round(score["rougeL"].fmeasure, 4)


def bleu4(hyp: str, ref: str) -> float:
    """Sentence BLEU-4 with add-1 smoothing."""
    hyp_tok = hyp.lower().split()
    ref_tok = ref.lower().split()
    return round(
        sentence_bleu([ref_tok], hyp_tok, smoothing_function=_smooth),
        4,
    )


def precision_at_k(extracted_phrases: list[str], reference_answers: list[str]) -> float:
    """
    Precision@K: fraction of extracted keyphrases that are substring-
    contained in any reference answer (case-insensitive).

    P@K = |{ep ∈ extracted : ∃ ra ∈ references, ep ⊆ ra}| / K
    """
    if not extracted_phrases:
        return 0.0
    hits = 0
    ref_joined = " ".join(reference_answers).lower()
    for phrase in extracted_phrases:
        if phrase.lower() in ref_joined:
            hits += 1
    return round(hits / len(extracted_phrases), 4)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loading  (SciQ — open access, no login required)
# ─────────────────────────────────────────────────────────────────────────────

def load_sciq_samples(n: int = 50) -> list[dict[str, Any]]:
    """
    Load n samples from the SciQ validation split.
    Each sample contains:
        support   : background paragraph (our "lecture note" input)
        question  : reference question
        correct_answer : reference answer string
    """
    print(f"[eval] Downloading SciQ dataset (n={n}) …")
    ds = load_dataset("allenai/sciq", split="validation", trust_remote_code=True)
    samples = []
    for item in ds:
        if item["support"].strip() and item["question"].strip():
            samples.append({
                "context":  item["support"],
                "question": item["question"],
                "answer":   item["correct_answer"],
            })
        if len(samples) >= n:
            break
    print(f"[eval] Loaded {len(samples)} samples.")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Per-sample evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_baseline(sample: dict, top_n: int = 5) -> dict[str, float]:
    """Run baseline pipeline on one sample and compute metrics."""
    try:
        _, sentences, paragraphs = process_input(text=sample["context"])
        keyphrases = tfidf_keyphrases(sentences, top_n=top_n)
        mcqs       = build_baseline_mcqs(sentences, keyphrases, top_n=top_n)

        # Pick the best-matching generated question (highest ROUGE-L vs reference)
        ref_q = sample["question"]
        best_rl = best_bl = 0.0
        for mcq in mcqs:
            rl = rouge_l(mcq["question"], ref_q)
            bl = bleu4(mcq["question"], ref_q)
            if rl > best_rl:
                best_rl, best_bl = rl, bl

        pak = precision_at_k(keyphrases, [sample["answer"]])
        return {"rouge_l": best_rl, "bleu4": best_bl, "precision_at_k": pak}
    except Exception:
        return {"rouge_l": 0.0, "bleu4": 0.0, "precision_at_k": 0.0}


def evaluate_transformer(sample: dict, top_n: int = 5) -> dict[str, float]:
    """Run transformer pipeline on one sample and compute metrics."""
    try:
        cleaned, sentences, paragraphs = process_input(text=sample["context"])
        result     = nlp_engine.run_transformer_pipeline(
            cleaned_text=cleaned,
            sentences=sentences,
            paragraphs=paragraphs,
            num_items=top_n,
        )
        keyphrases = [fc["term"] for fc in result["flashcards"]]
        mcqs       = result["mcqs"]

        ref_q  = sample["question"]
        best_rl = best_bl = 0.0
        for mcq in mcqs:
            rl = rouge_l(mcq["question"], ref_q)
            bl = bleu4(mcq["question"], ref_q)
            if rl > best_rl:
                best_rl, best_bl = rl, bl

        pak = precision_at_k(keyphrases, [sample["answer"]])
        return {"rouge_l": best_rl, "bleu4": best_bl, "precision_at_k": pak}
    except Exception:
        return {"rouge_l": 0.0, "bleu4": 0.0, "precision_at_k": 0.0}


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(n_samples: int = 50) -> None:
    samples = load_sciq_samples(n=n_samples)

    # ── Load transformer models ───────────────────────────────────────────────
    print("[eval] Loading transformer models …")
    t_load = time.time()
    nlp_engine.load_models()
    print(f"[eval] Models loaded in {time.time() - t_load:.1f}s")

    baseline_scores: list[dict[str, float]]    = []
    transformer_scores: list[dict[str, float]] = []

    print(f"\n[eval] Evaluating {n_samples} samples …")
    for i, sample in enumerate(samples, 1):
        b_scores = evaluate_baseline(sample)
        t_scores = evaluate_transformer(sample)
        baseline_scores.append(b_scores)
        transformer_scores.append(t_scores)

        if i % 10 == 0 or i == len(samples):
            print(f"  → {i}/{len(samples)} samples evaluated")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    def mean(lst: list[float]) -> float:
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    metrics = ["rouge_l", "bleu4", "precision_at_k"]

    baseline_avg    = {m: mean([s[m] for s in baseline_scores])    for m in metrics}
    transformer_avg = {m: mean([s[m] for s in transformer_scores]) for m in metrics}

    # ── Pretty table ──────────────────────────────────────────────────────────
    rows = [
        {
            "Pipeline":        "TF-IDF + Rule-Based (Baseline)",
            "ROUGE-L (↑)":     baseline_avg["rouge_l"],
            "BLEU-4 (↑)":      baseline_avg["bleu4"],
            "Precision@K (↑)": baseline_avg["precision_at_k"],
        },
        {
            "Pipeline":        "KeyBERT + T5-QG (Transformer)",
            "ROUGE-L (↑)":     transformer_avg["rouge_l"],
            "BLEU-4 (↑)":      transformer_avg["bleu4"],
            "Precision@K (↑)": transformer_avg["precision_at_k"],
        },
    ]
    df = pd.DataFrame(rows).set_index("Pipeline")

    print("\n" + "=" * 65)
    print("   EVALUATION RESULTS  —  NLP-23 Lecture Notes Generator")
    print(f"   Dataset: SciQ  |  Samples: {n_samples}")
    print("=" * 65)
    print(df.to_string())
    print("=" * 65)

    # Delta row
    delta = {m: round(transformer_avg[m] - baseline_avg[m], 4) for m in metrics}
    print(
        f"\n  Transformer Δ vs Baseline:\n"
        f"    ROUGE-L:      {delta['rouge_l']:+.4f}\n"
        f"    BLEU-4:       {delta['bleu4']:+.4f}\n"
        f"    Precision@K:  {delta['precision_at_k']:+.4f}\n"
    )

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = Path(__file__).parent / "results.json"
    output = {
        "n_samples":    n_samples,
        "baseline":     baseline_avg,
        "transformer":  transformer_avg,
        "delta":        delta,
        "per_sample": {
            "baseline":    baseline_scores,
            "transformer": transformer_scores,
        },
    }
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"  Results saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate baseline vs transformer NLP pipelines on SciQ."
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=50,
        help="Number of SciQ samples to evaluate (default: 50)",
    )
    args = parser.parse_args()
    run_evaluation(n_samples=args.n_samples)
