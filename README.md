# COEN870 Hausa University Administrative Chatbot

**Student:** Abdulazeez Lawali  
**Registration:** P25EGCP8044  
**Programme:** MSc Artificial Intelligence, Department of Computer Engineering, Ahmadu Bello University, Zaria  
**Course:** COEN870 — Natural Language Processing

## What is implemented

This package contains a **Hausa, dataset-backed retrieval prototype** implemented with Streamlit. It retrieves the closest supported Hausa question using character-level TF-IDF (character-boundary n-grams, 2–5) and returns the corresponding pre-written Hausa reference answer with a printed handbook page. It abstains when the best similarity score is below a provisional threshold.

This is not a generative RAG system, a trained intent classifier, or a completed reproduction of the full AfriWOZ research pipeline. The interface does not generate new answers.

## Dataset snapshot

The active CSV has 49 records: 29 supported records and 20 unsupported abstention tests. S09 is excluded from the active dataset. Only three records have the exact `REVIEWED` status. Twenty-six supported records are user-approved but still pending independent Hausa linguistic review. The app therefore displays a clear warning that the Hausa content requires further validation.

The dataset audit corrected two source-page references:
- C002: printed page **129** (PDF physical page 143), not 130.
- S07: printed page **67** (PDF physical page 81), where section 6.5(iv) supports acknowledgement within five working days and communication of intended action within five working days.

See `docs/HANDBOOK_EVIDENCE_MAP.md` and `docs/DATASET_FREEZE_AND_AUDIT.md`.

## Run the prototype

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app reads `data/dataset/COEN870_Hausa_Dataset_Reviewed_17-12-2026.csv` relative to its own directory.

## Reproducibility and academic integrity

- The retrieval method is TF-IDF with `char_wb` n-grams (2–5), cosine similarity and a provisional threshold of 0.45.
- The threshold is **not calibrated** on a held-out Hausa validation set and the score is not a probability.
- No intent classifier was trained; no SVM/FastKAN results are claimed.
- No comparative evaluation of three required techniques has been completed; do not invent metrics.
- The English COEN872 benchmark is not a Hausa COEN870 result.
- A proper evaluation requires record-level independent Hausa review, source verification, grouped data splitting by base question/topic, and actual execution of the planned model comparisons.

## Package contents

- `app.py` — Hausa Streamlit retrieval prototype.
- `data/dataset/COEN870_Hausa_Dataset_Reviewed_17-12-2026.csv` — active 49-record dataset.
- `data/raw/ABU_Handbook.pdf` — source handbook used for page checks.
- `docs/HANDBOOK_EVIDENCE_MAP.md` — corrected evidence map.
- `docs/DATASET_FREEZE_AND_AUDIT.md` — dataset counts and audit notes.
- `docs/IMPLEMENTATION_REPORT.md` — honest implementation report.
- `docs/RUN_GUIDE.md` — setup and run instructions.
- `docs/TEST_REPORT.md` — checks performed and limitations.
- `docs/LIMITATIONS_AND_NEXT_STEPS.md` — outstanding academic work.
- `docs/REPLICATION_AND_EXPERIMENT_PLAN.md`, `docs/EXPERIMENT_PROTOCOL.md` — planned, not completed, experiments.
