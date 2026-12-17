# COEN870 Hausa Chatbot — Report and 5-minute presentation guide

**Project title:** Development of a Hausa-Based University Administrative Chatbot Using Retrieval-Augmented Natural Language Processing: An ABU Zaria Case Study  
**Student:** Abdulazeez Lawali  
**Registration number:** P25EGCP8044

> This is a structured writing guide, not a completed results report. Replace every bracketed field only after the corresponding work has been completed. Do not insert COEN872 English results as COEN870 Hausa results.

## Recommended eight-slide structure

### Slide 1 — Title and project overview (0:00–0:25)
- Project title, student details, course and department.
- One-sentence aim: answer common ABU administrative questions in Hausa using handbook-grounded retrieval and an explicit abstention mechanism.

### Slide 2 — Background and problem (0:25–0:55)
- University administrative information is often presented in formal English documents.
- Hausa-speaking users may benefit from asking questions in Hausa.
- The system must avoid fabricating policies: responses should be traceable to the ABU Handbook and unsupported questions should receive a polite abstention.

### Slide 3 — Aim, objectives and research questions (0:55–1:20)
**Aim:** Develop and evaluate a Hausa-language administrative chatbot grounded in ABU institutional documentation.

**Objectives:** (1) prepare a source-grounded Hausa question set; (2) compare at least three text representations/features; (3) compare SVM and FastKAN for the explicitly defined intent-classification task; (4) integrate retrieval, evidence display and abstention; (5) evaluate classification and end-to-end answer quality.

**Research questions:** Which representation performs best with the selected classifiers? Can retrieval provide evidence-backed answers to Hausa questions? How reliably does the system abstain when the handbook does not support an answer?

### Slide 4 — Related work and replication (1:20–1:55)
- Summarise the selected recent Hausa/low-resource dialogue research and its data preparation/evaluation procedure.
- State precisely which component is replicated/adapted and which is not.
- Suggested reference to discuss: Adewumi et al. (2023), AfriWOZ. Verify the final bibliographic details and explain that this project adapts the human-reviewed low-resource dialogue-data workflow; it does not claim to reproduce the complete AfriWOZ model.

### Slide 5 — Dataset and methodology (1:55–2:35)
- Source: supplied ABU Handbook; show the printed-page evidence map.
- Report actual counts after review: [number of approved Hausa questions], [number of approved Hausa answers], [number of unsupported examples].
- Explain reviewer, translation corrections, intent labels, group-aware train/validation/test split, and how paraphrases were kept together.
- Clearly separate intent-classification data from answerable retrieval-QA examples and abstention examples.

### Slide 6 — System architecture and implementation (2:35–3:20)
Suggested flow: Hausa user question → text representation/intent model → retrieve relevant handbook passage → evidence/answer generation → confidence/evidence check → Hausa response with source or abstention.
- Feature/representation methods selected: [c-TF-IDF], [Model2Vec/Potion], [BERTopic] (describe the exact role of each; do not imply they are interchangeable).
- Classifiers: SVM and FastKAN.
- Interface: Streamlit or Gradio.
- Show one genuine screenshot from the running application, if available.

### Slide 7 — Experiments and results (3:20–4:20)
Insert only measured results from `results/intent_classification/comparison.csv` and the separate retrieval/end-to-end evaluation.
- Dataset split sizes: [train], [validation], [test].
- Report accuracy and macro-F1; include per-class precision/recall/F1 and confusion matrix where space permits.
- Compare all completed representation × classifier combinations.
- Report retrieval evidence accuracy/recall and abstention performance separately.
- State hardware, runtime, package versions, random seed and limitations.
- If experiments have not completed, label this slide **“Experiments pending — no validated results yet”** rather than inventing numbers.

### Slide 8 — Conclusion, limitations and future work (4:20–5:00)
- Summarise what was implemented and what the measured results support.
- Limitations: small reviewed dataset, handbook-only coverage, Hausa dialect/orthography variation, possible ambiguity in source passages, and model/runtime constraints.
- Future work: expand reviewed examples with Hausa speakers, add more institutional sources, improve retrieval/reranking and conduct user evaluation.

## Five-minute narration cues

Use the slide timings above as a guide. Speak naturally; do not read every bullet. Explain the key distinction: the intent classifier identifies the type/scope of a question, while the retrieval component finds handbook evidence. A classifier score is not proof that an administrative answer is correct. The evidence check and abstention mechanism are therefore essential.

## Final submission checklist

- [ ] Every Hausa question used in an experiment has been reviewed by a competent Hausa speaker.
- [ ] Hausa answers have been separately checked against the cited printed handbook pages.
- [ ] Unsupported examples are not assigned fabricated reference answers.
- [ ] Grouped splits prevent paraphrases of one base question crossing partitions.
- [ ] At least three lecturer-approved techniques are implemented and their roles are accurately described.
- [ ] SVM and FastKAN are compared on the same task and the same held-out test set.
- [ ] Retrieval and answer-grounding metrics are reported separately from intent-classification metrics.
- [ ] Results are copied from saved experiment outputs, not estimated or invented.
- [ ] App screenshot, source evidence, limitations and reproducibility details are included.
- [ ] Presentation contains no more than eight slides and narration is approximately five minutes.
