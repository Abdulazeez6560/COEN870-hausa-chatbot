# Research replication and experiment plan

## Selected reference

Adewumi, T. et al. (2023). **AfriWOZ: Corpus for Exploiting Cross-Lingual Transfer for Dialogue Generation in Low-Resource, African Languages.** 2023 International Joint Conference on Neural Networks (IJCNN). DOI: 10.1109/IJCNN54540.2023.10191208. Preprint: arXiv:2204.08083.

### Why this paper is relevant

The study created Hausa dialogue data by translating English task-oriented dialogue data and having translations reviewed by Hausa speakers. It compared dialogue-generation models and used both automatic evaluation and native-speaker human evaluation. It is a suitable methodological reference for building and validating a Hausa conversational dataset.

### What will be replicated

This project will adapt, not claim to reproduce the whole AfriWOZ system:

1. Prepare Hausa conversational examples from an English source set, with native-speaker translation and review.
2. Keep training, validation and test partitions separate.
3. Record translation/review provenance and document Hausa spelling, terminology and code-switching decisions.
4. Use a human evaluation sheet for relevance, correctness, fluency and usefulness, with at least two independent Hausa reviewers where feasible.
5. Report automatic and human evaluation separately.

The project differs from AfriWOZ because it is a domain-specific, evidence-grounded university administrative chatbot, not an open-domain generative dialogue model. Its source of truth is the ABU Handbook of Administrative Procedures.

## COEN870 model/feature experiment mapping

The assignment's specified methods and models must be implemented and compared independently of the RAG retrieval pipeline. Proposed minimum comparison:

- Feature/representation methods implemented in the starter: c-TF-IDF, multilingual Model2Vec, and BERTopic topic features. BERTopic uses c-TF-IDF topic representations; its topic assignments/probabilities form the classifier features. This distinction must be explained in the report.
- Classifiers: SVM and FastKAN. FasterKAN may replace FastKAN only if the course brief/supervisor permits and a reproducible implementation is available.
- Evaluate classification using accuracy, precision, recall, macro-F1 and confusion matrix. Use identical splits and labels for fair comparison.
- Evaluate retrieval independently using Recall@k, MRR and evidence/page correctness.
- Evaluate chatbot answers with a reviewer rubric: factual correctness, evidence support, Hausa fluency, relevance and completeness.

Do not claim a result until the relevant experiment has actually run. Keep COEN872 English benchmark scores out of COEN870 Hausa result tables.

## Proposed intent labels

Use a manageable set based on the handbook sections and questions actually supported by the source, for example: admission, registration, examinations, transcripts/results, fees/finance, student records, staff/admin procedures, and out-of-scope. Merge labels if the reviewed dataset is too small to support reliable classification.

## Dataset integrity

- The existing 49-row English benchmark is only a translation scaffold/reference; it is not a completed Hausa dataset.
- Do not machine-translate and mark rows as human-reviewed.
- A Hausa question and its reference answer must be reviewed by a competent Hausa speaker against the cited handbook passage.
- Split by underlying question/topic before generating paraphrases to avoid leakage across train/test.
- Keep unsupported questions in the evaluation set to test safe abstention.
