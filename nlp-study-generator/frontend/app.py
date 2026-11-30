"""
frontend/app.py
───────────────
Streamlit frontend for the NLP Study Generator.

Features
────────
• Sidebar: model mode, num items, backend URL
• Main area: paste text OR upload .txt/.pdf
• Three tabs after generation:
    Tab 1 — Study Flashcards (expandable cards)
    Tab 2 — Practice MCQ Quiz (radio + score)
    Tab 3 — Export Study Pack (CSV + JSON download)
"""

from __future__ import annotations

import io
import json
import random
import time
from typing import Any

import pandas as pd
import requests
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page configuration  (must be FIRST Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Lecture Study Assistant",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS for a clean academic look
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global typography ─────────────────────────── */
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }

    /* ── App background ───────────────────────────── */
    .stApp { background: #ffffff; }
    [data-testid="stSidebar"] { min-width: 320px; }
    [data-testid="stSidebar"] > div:first-child { padding-top: 0.5rem; }
    [data-testid="stSidebar"] h2 { font-size: 1.16rem; }
    [data-testid="stSidebar"] hr { margin: 1.2rem 0; }
    .block-container { padding-top: 1.25rem; padding-bottom: 1.5rem; }
    [data-testid="stHeader"] { background: #ffffff; }

    /* ── Visible headings and tabs ────────────────── */
    h1, h2, h3, h4, h5, h6,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4 {
        color: #1a1a2e !important;
    }
    .stTabs [role="tab"] {
        color: #475569 !important;
        opacity: 1 !important;
    }
    .stTabs [role="tab"][aria-selected="true"] {
        color: #4361ee !important;
        border-bottom: 3px solid #4361ee !important;
    }
    [data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] {
        color: #333333;
    }

    /* ── Sidebar ──────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: #20264f;
        color: #f8fafc;
    }
    section[data-testid="stSidebar"] * { color: #e8ecff !important; }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label { color: #f8fafc !important; }
    section[data-testid="stSidebar"] [data-testid="stSlider"] div[data-baseweb="slider"] > div > div {
        background: #4b72ff;
    }
    section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
        background: #ff3149;
    }

    /* ── Flashcard ────────────────────────────────── */
    .flashcard {
        background: #ffffff;
        border-left: 5px solid #4361ee;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        transition: box-shadow .2s;
    }
    .flashcard:hover { box-shadow: 0 4px 16px rgba(67,97,238,0.18); }
    .flashcard .term {
        font-size: 1.08rem; font-weight: 700; color: #4361ee;
        margin-bottom: 6px;
    }
    .flashcard .defn { font-size: 0.95rem; color: #333; line-height: 1.6; }

    /* ── MCQ card ─────────────────────────────────── */
    .mcq-card {
        background: #ffffff;
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    }
    .mcq-question { font-weight: 600; font-size: 1.0rem; color: #1a1a2e; }

    /* ── Score badge ──────────────────────────────── */
    .score-badge {
        display: inline-block;
        background: #4361ee; color: white;
        border-radius: 24px; padding: 8px 24px;
        font-size: 1.3rem; font-weight: 700;
        margin: 12px 0;
    }

    /* ── Tab styling ──────────────────────────────── */
    .stTabs [role="tablist"] { gap: 8px; }
    .stTabs [role="tab"] {
        border-radius: 8px 8px 0 0 !important;
        font-weight: 600 !important;
    }

    /* ── Buttons ──────────────────────────────────── */
    .stButton > button {
        border-radius: 6px; font-weight: 600;
        background: #4b72ff; color: white; border: none;
        padding: 0.65rem 1.5rem;
        transition: background .2s;
    }
    .stButton > button:hover { background: #385be0; }

    /* ── Correct / wrong indicators ──────────────── */
    .correct { color: #2d6a4f; font-weight: 700; }
    .wrong   { color: #d62828; font-weight: 700; }
    .context-box {
        background: #edf2fb; border-radius: 6px;
        padding: 8px 12px; font-size: 0.88rem; color: #333;
        margin-top: 6px; border-left: 3px solid #4361ee;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Session state defaults
# ─────────────────────────────────────────────────────────────────────────────
for key, default in [
    ("flashcards",   []),
    ("mcqs",         []),
    ("summary",      []),
    ("source_text",  ""),
    ("source_file_bytes", None),
    ("source_filename", ""),
    ("submitted",    False),
    ("answers",      {}),
    ("score",        None),
    ("stats",        {}),
    ("mode_used",    ""),
    ("quiz_seed",    42),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — settings
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Study settings")

    backend_url = "http://localhost:8000"

    model_mode = st.selectbox(
        "Generation mode",
        options=["transformer", "baseline"],
        index=0,
        format_func=lambda x: (
            "Transformer — detailed" if x == "transformer"
            else "Baseline — fast"
        ),
        help=(
            "Transformer uses KeyBERT and T5 for more natural questions.\n"
            "Baseline uses TF-IDF and rule-based question generation."
        ),
    )

    num_items = st.slider(
        "Questions per batch",
        min_value=3,
        max_value=100,
        value=10,
        step=1,
    )

    st.markdown("---")
    st.markdown("**About the modes**")
    st.caption(
        "Transformer: KeyBERT finds key terms and T5 writes questions; more detailed but slower.\n\n"
        "Baseline: faster classical NLP and lower resource usage."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Input area
# ─────────────────────────────────────────────────────────────────────────────
col_text, col_file = st.columns([3, 2], gap="large")

with col_text:
    user_text = st.text_area(
        label="lecture_notes",
        label_visibility="collapsed",
        placeholder=(
            "Paste your lecture notes here..."
        ),
        value=(
            "3. Tokenization: Split text into individual words.\n"
            "4. Normalization: Convert text into a standard format.\n"
            "5. Feature Extraction: Convert text into numerical representations.\n"
            "6. Model Processing: Apply machine learning or deep learning models.\n"
            "7. Output: Generate the final result.\n"
            "Example:\n"
            "Input: \"I LOVE Natural Language Processing!\"\n"
            "- Cleaning: \"I LOVE Natural Language Processing\"\n"
            "- Lowercasing: \"i love natural language processing\"\n"
            "- Tokenization: [\"I\", \"love\", \"natural\", \"language\", \"processing\"]\n"
            "- Feature extraction: Convert words into numerical representations.\n"
            "Output: The model can classify or understand the text.\n"
            "8. Challenges in Natural Language Processing"
        ),
        height=310,
    )

with col_file:
    st.markdown("Upload .txt or .pdf")
    uploaded_file = st.file_uploader(
        "Upload lecture file",
        label_visibility="collapsed",
        type=["txt", "pdf"],
        help="200MB per file • TXT, PDF",
    )
    if uploaded_file:
        st.caption(f"{uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")

st.markdown("")

# ── Generate button ───────────────────────────────────────────────────────────
gen_col, _ = st.columns([2.5, 5])
with gen_col:
    generate_btn = st.button(
        "Generate Study Pack",
        icon=":material/bolt:",
        width="stretch",
    )

# ─────────────────────────────────────────────────────────────────────────────
# API call
# ─────────────────────────────────────────────────────────────────────────────
if generate_btn:
    has_text = bool(user_text and user_text.strip())
    has_file = uploaded_file is not None

    if not has_text and not has_file:
        st.warning("⚠️ Please paste some text **or** upload a file before generating.")
    else:
        with st.spinner(
            f"🔄 Running **{model_mode}** pipeline — this may take 20–60 s on first run …"
        ):
            try:
                data: dict[str, Any] = {}
                form_fields = {
                    "num_items": str(num_items),
                    "mode":      model_mode,
                }

                if has_file:
                    file_bytes = uploaded_file.read()
                    files = {
                        "file": (uploaded_file.name, io.BytesIO(file_bytes), "application/octet-stream")
                    }
                    if has_text:
                        form_fields["text"] = user_text
                    resp = requests.post(
                        f"{backend_url}/api/generate",
                        data=form_fields,
                        files=files,
                        timeout=300,
                    )
                else:
                    form_fields["text"] = user_text
                    resp = requests.post(
                        f"{backend_url}/api/generate",
                        data=form_fields,
                        timeout=300,
                    )

                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.flashcards  = data.get("flashcards", [])
                    st.session_state.mcqs        = data.get("mcqs", [])
                    st.session_state.summary     = data.get("summary", [])
                    st.session_state.stats       = data.get("stats", {})
                    st.session_state.mode_used   = data.get("mode", model_mode)
                    st.session_state.source_text = user_text if has_text else ""
                    if has_file:
                        st.session_state.source_file_bytes = file_bytes
                        st.session_state.source_filename = uploaded_file.name
                    st.session_state.submitted   = False
                    st.session_state.answers     = {}
                    st.session_state.score       = None
                    st.session_state.quiz_seed   = random.randint(0, 9999)
                    st.success(
                        f"✅ Generated **{len(st.session_state.flashcards)} flashcards** "
                        f"and **{len(st.session_state.mcqs)} MCQs** "
                        f"({st.session_state.stats.get('sentences_extracted', '?')} sentences parsed)"
                    )
                else:
                    detail = resp.json().get("detail", resp.text)
                    st.error(f"❌ API Error {resp.status_code}: {detail}")

            except requests.exceptions.ConnectionError:
                st.error(
                    f"❌ Cannot connect to the backend at **{backend_url}**.\n\n"
                    "Make sure FastAPI is running:\n"
                    "```bash\npython -m uvicorn backend.main:app --port 8000\n```"
                )
            except Exception as exc:
                st.error(f"❌ Unexpected error: {exc}")

# ─────────────────────────────────────────────────────────────────────────────
# Results area (only shown after successful generation)
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.flashcards or st.session_state.mcqs:

    st.markdown("---")
    mode_badge = (
        "Transformer mode"
        if st.session_state.mode_used == "transformer"
        else "Fast baseline mode"
    )
    st.markdown(f"**Mode used:** `{mode_badge}`")

    tab_summary, tab_flash, tab_quiz, tab_export = st.tabs([
        "📚  Chapter Summary",
        "🃏  Study Flashcards",
        "📝  Practice MCQ Quiz",
        "📦  Export Study Pack",
    ])

    # ── TAB 1: Summary ───────────────────────────────────────────────────────
    with tab_summary:
        st.markdown("### 📚 Chapter Summary")
        summary = st.session_state.summary
        if summary:
            for i, sentence in enumerate(summary, 1):
                st.markdown(f"**{i}.** {sentence}")
        else:
            st.info("No summary points were generated.")

    # ── TAB 1: Flashcards ────────────────────────────────────────────────────
    with tab_flash:
        cards = st.session_state.flashcards
        if not cards:
            st.info("No flashcards were generated.")
        else:
            st.markdown(f"### 🃏 {len(cards)} Flashcards")
            for i, card in enumerate(cards, 1):
                term = card.get("term", "").title()
                defn = card.get("definition", "")
                with st.expander(f"**Card {i}: {term}**", expanded=(i <= 3)):
                    st.markdown(
                        f"<div class='flashcard'>"
                        f"<div class='term'>📌 {term}</div>"
                        f"<div class='defn'>{defn}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    # ── TAB 2: MCQ Quiz ──────────────────────────────────────────────────────
    with tab_quiz:
        mcqs = st.session_state.mcqs
        if not mcqs:
            st.info("No MCQs were generated.")
        else:
            st.markdown(f"### 📝 {len(mcqs)}-Question Quiz")

            more_mcqs = st.button(
                "Generate more MCQs",
                width="content",
            )
            if more_mcqs:
                try:
                    target_count = len(mcqs) + num_items
                    form_fields = {
                        "num_items": str(target_count),
                        "mode": st.session_state.mode_used or model_mode,
                    }
                    source_text = st.session_state.source_text
                    source_bytes = st.session_state.source_file_bytes
                    if source_text:
                        form_fields["text"] = source_text
                    if source_bytes:
                        files = {
                            "file": (
                                st.session_state.source_filename or "study-material.txt",
                                io.BytesIO(source_bytes),
                                "application/octet-stream",
                            )
                        }
                        resp = requests.post(
                            f"{backend_url}/api/generate",
                            data=form_fields,
                            files=files,
                            timeout=300,
                        )
                    elif source_text:
                        resp = requests.post(
                            f"{backend_url}/api/generate",
                            data=form_fields,
                            timeout=300,
                        )
                    else:
                        resp = None

                    if resp is not None and resp.status_code == 200:
                        new_mcqs = resp.json().get("mcqs", [])
                        existing_questions = {
                            mcq.get("question", "") for mcq in st.session_state.mcqs
                        }
                        added = [
                            mcq for mcq in new_mcqs
                            if mcq.get("question", "") not in existing_questions
                        ]
                        st.session_state.mcqs.extend(added)
                        st.session_state.submitted = False
                        st.session_state.answers = {}
                        st.session_state.score = None
                        st.session_state.quiz_seed = random.randint(0, 9999)
                        if added:
                            st.success(f"Added {len(added)} new MCQs.")
                        else:
                            st.info(
                                "No new unique questions were found in this material. "
                                "Try a longer chapter or another generation mode."
                            )
                        st.rerun()
                    elif resp is not None:
                        st.error(
                            f"Could not generate more MCQs: "
                            f"{resp.json().get('detail', resp.text)}"
                        )
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to the study generator backend.")
                except Exception as exc:
                    st.error(f"Unexpected error: {exc}")

            with st.form("quiz_form"):
                answers: dict[int, str] = {}
                for i, mcq in enumerate(mcqs):
                    question = mcq.get("question", f"Question {i+1}")
                    options  = mcq.get("options", [])

                    st.markdown(
                        f"<div class='mcq-card'>"
                        f"<div class='mcq-question'>Q{i+1}. {question}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    if options:
                        chosen = st.radio(
                            label=f"q_{i}",
                            label_visibility="collapsed",
                            options=options,
                            index=None,
                            key=f"radio_{i}_{st.session_state.quiz_seed}",
                        )
                        answers[i] = chosen or ""
                    st.markdown("")

                submitted = st.form_submit_button(
                    "🎯 Submit Quiz", width="content"
                )

            if submitted:
                st.session_state.answers   = answers
                st.session_state.submitted = True
                correct = sum(
                    1 for i, mcq in enumerate(mcqs)
                    if answers.get(i, "") == mcq.get("correct_answer", "")
                )
                st.session_state.score = (correct, len(mcqs))

            if st.session_state.submitted and st.session_state.score:
                correct, total = st.session_state.score
                pct = int(100 * correct / total) if total else 0
                st.markdown(
                    f"<div class='score-badge'>🏆 Score: {correct} / {total}  ({pct}%)</div>",
                    unsafe_allow_html=True,
                )
                if pct == 100:
                    st.balloons()

                st.markdown("### 📋 Review Answers")
                for i, mcq in enumerate(mcqs):
                    correct_ans  = mcq.get("correct_answer", "")
                    user_ans     = st.session_state.answers.get(i, "")
                    context      = mcq.get("context", "")
                    is_correct   = user_ans == correct_ans
                    icon  = "✅" if is_correct else "❌"
                    color = "correct" if is_correct else "wrong"

                    with st.expander(
                        f"{icon} Q{i+1}: {mcq.get('question', '')[:80]}…",
                        expanded=not is_correct,
                    ):
                        st.markdown(
                            f"<span class='{color}'>Your answer:</span> {user_ans or '*(no answer)*'}<br>"
                            f"<span class='correct'>Correct answer:</span> {correct_ans}",
                            unsafe_allow_html=True,
                        )
                        if context:
                            st.markdown(
                                f"<div class='context-box'>"
                                f"<strong>📖 Context:</strong> {context}"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

    # ── TAB 3: Export ────────────────────────────────────────────────────────
    with tab_export:
        st.markdown("### 📦 Export Your Study Pack")

        flashcards = st.session_state.flashcards
        mcqs       = st.session_state.mcqs

        # ── Flashcards export ────────────────────────────────────────────────
        st.markdown("#### 🃏 Flashcards")
        col_fc_csv, col_fc_json = st.columns(2)

        if flashcards:
            fc_df  = pd.DataFrame(flashcards)

            # CSV
            fc_csv = fc_df.to_csv(index=False).encode("utf-8")
            col_fc_csv.download_button(
                label="⬇️ Download Flashcards CSV",
                data=fc_csv,
                file_name="flashcards.csv",
                mime="text/csv",
                width="stretch",
            )
            # JSON
            fc_json = json.dumps(flashcards, indent=2, ensure_ascii=False).encode("utf-8")
            col_fc_json.download_button(
                label="⬇️ Download Flashcards JSON",
                data=fc_json,
                file_name="flashcards.json",
                mime="application/json",
                width="stretch",
            )
            st.dataframe(fc_df, width="stretch", height=200)
        else:
            st.info("No flashcards to export.")

        # ── MCQ export ───────────────────────────────────────────────────────
        st.markdown("#### 📝 MCQs")
        col_mcq_csv, col_mcq_json = st.columns(2)

        if mcqs:
            mcq_rows = []
            for m in mcqs:
                mcq_rows.append({
                    "question":      m.get("question", ""),
                    "option_A":      m["options"][0] if len(m.get("options", [])) > 0 else "",
                    "option_B":      m["options"][1] if len(m.get("options", [])) > 1 else "",
                    "option_C":      m["options"][2] if len(m.get("options", [])) > 2 else "",
                    "option_D":      m["options"][3] if len(m.get("options", [])) > 3 else "",
                    "correct_answer": m.get("correct_answer", ""),
                    "context":       m.get("context", ""),
                })
            mcq_df = pd.DataFrame(mcq_rows)

            # CSV
            mcq_csv = mcq_df.to_csv(index=False).encode("utf-8")
            col_mcq_csv.download_button(
                label="⬇️ Download MCQs CSV",
                data=mcq_csv,
                file_name="mcqs.csv",
                mime="text/csv",
                width="stretch",
            )
            # JSON
            mcq_json = json.dumps(mcqs, indent=2, ensure_ascii=False).encode("utf-8")
            col_mcq_json.download_button(
                label="⬇️ Download MCQs JSON",
                data=mcq_json,
                file_name="mcqs.json",
                mime="application/json",
                width="stretch",
            )
            st.dataframe(mcq_df, width="stretch", height=220)
        else:
            st.info("No MCQs to export.")

        # ── Combined pack ─────────────────────────────────────────────────────
        st.markdown("#### 📚 Full Study Pack (Combined JSON)")
        if flashcards or mcqs:
            pack = {
                "mode":       st.session_state.mode_used,
                "summary":    st.session_state.summary,
                "flashcards": flashcards,
                "mcqs":       mcqs,
            }
            pack_json = json.dumps(pack, indent=2, ensure_ascii=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Full Study Pack JSON",
                data=pack_json,
                file_name="study_pack.json",
                mime="application/json",
                width="content",
            )

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#999; font-size:0.85rem;'>"
    "Lecture Notes to Summary, Flashcards and Quiz Generator"
    "</p>",
    unsafe_allow_html=True,
)
