# Implementation plan and acceptance checks

## Phase 1 — verify reusable baseline
- Confirm exact handbook version and page mapping.
- Install dependencies in a clean environment.
- Run ingestion and a small set of English retrieval smoke tests.
- Log failures and fix relative paths before any Hausa adaptation.

## Phase 2 — Hausa data
- Translate and review all selected questions and evidence-backed answers.
- Define intent classes and assign labels.
- Create leakage-resistant train/validation/test splits.

## Phase 3 — course-required methods
- Choose three required representations with clear task fit.
- Compare SVM and FastKAN (or an approved alternative) on the same splits and labels.
- Report accuracy, precision, recall and F1; include per-class results.
- Evaluate retrieval with Recall@k and MRR using gold passage IDs/pages.

## Phase 4 — integrated chatbot
- Route or classify Hausa queries where useful.
- Retrieve source passages; show page citations.
- Abstain when no evidence meets a validation-set threshold.
- Build Gradio or Streamlit interface and test supported/unsupported queries.

## Acceptance checklist
- [ ] Hausa text reviewed by a fluent speaker.
- [ ] Dataset split and label definitions documented.
- [ ] Recent paper selected and replication protocol documented.
- [ ] Three required techniques implemented.
- [ ] Two required models trained and evaluated.
- [ ] Retrieval and end-to-end metrics measured separately.
- [ ] Unsupported-question behaviour tested.
- [ ] App displays evidence and source pages.
- [ ] All results reproducible from saved commands/configuration.
