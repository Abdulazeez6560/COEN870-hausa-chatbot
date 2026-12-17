# COEN870 Hausa chatbot: experiment protocol

## Data gate
No experiment may run on the English scaffold or on machine-translated rows marked as unreviewed. Each eligible example must have a Hausa question, Hausa reference answer, a reviewer, and `review_status=REVIEWED`. The reviewer must verify the answer against the cited ABU Handbook page. Unsupported questions must remain in the held-out evaluation set for abstention testing and must not be treated as ordinary answerable intent examples without documenting the label design.

## Intent classification comparison
The starter implements three representations: (1) class-based TF-IDF (c-TF-IDF), (2) multilingual Model2Vec embeddings, and (3) BERTopic topic features. Each representation is compared with the two required classifiers: linear SVM and FastKAN. Use identical fixed train/validation/test splits and report accuracy, macro precision, macro recall and macro-F1. Report confusion matrices and runtime. Because the dataset is small, also report per-class support and discuss instability; do not claim statistical significance from a single split.

## Retrieval and answer evaluation
Evaluate retrieval separately from intent classification using Recall@1/3/5, MRR, and whether the retrieved passage/page is correct. Evaluate generated answers with human ratings for factual correctness, evidence support, Hausa fluency, relevance and completeness. At least two Hausa reviewers are preferred. Include unsupported questions and report correct abstention rate and false-answer rate.

## Reproducibility
- Random seed: 42.
- Preserve the CSV split files once generated; do not regenerate them between model comparisons.
- Fit vocabulary, class weights, feature selection and topic models using training data only.
- Record package versions, hardware, model IDs, date, and any failed runs.
- Do not copy COEN872 English benchmark metrics into COEN870 results.
