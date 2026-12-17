# Hausa dataset preparation protocol

1. Use the ABU Handbook as the authoritative source. Record the printed page and section for every supported example.
2. Translate each English question into natural Hausa; do not translate word-for-word where that distorts meaning.
3. Write a Hausa reference answer that preserves the handbook's meaning. Keep important institutional terms consistent and optionally retain the English term in parentheses where needed.
4. Have a second fluent Hausa reviewer independently check the question and answer against the cited passage. Record reviewer and status.
5. Mark examples `SUPPORTED` only when the cited handbook passage directly supports the answer. Keep unsupported questions separately for abstention testing.
6. Add intent labels only after defining a stable label taxonomy (e.g. admission, registration, examination, transcript, extension).
7. Split by canonical question/source passage before generating paraphrases. Keep paraphrases of the same underlying question in one split to avoid leakage.
8. Maintain a change log and dataset version. Do not put personal student records or sensitive data in the dataset.

## Suggested fields
`id`, `english_question`, `hausa_question_translation`, `hausa_question_reviewed`, `hausa_reference_answer`, `english_reference_answer`, `source_section`, `printed_page`, `evidence_status`, `intent_label`, `translator`, `reviewer`, `review_status`, `notes`.


## First-pass translation status
The `hausa_question_translation` column now contains draft Hausa translations for all 49 scaffold questions. These are working drafts only. A fluent Hausa reviewer must correct spelling, grammar, administrative terminology, and natural phrasing. Copy the approved wording into `hausa_question_reviewed`, record the reviewer, and change `review_status` to `REVIEWED` only after checking the corresponding reference answer against the official handbook. The English keyword notes are not complete reference answers.

## Separate review gates and leakage controls

Question review and answer review are independent. A row can enter intent
classification only when its Hausa question is marked `REVIEWED`, its reviewed
question text is non-empty, and its `intent_label` is supplied and checked.
Unsupported/out-of-scope questions may be included in intent classification
when reviewed and labelled, but they must not be used as answer-generation
examples. The script writes `supported_qa_reviewed.csv` only when a supported
row has a separately approved/reviewed Hausa answer. It also writes
`abstention_reviewed.csv` for reviewed unsupported examples.

If paraphrases are added, populate a `question_group_id` column so variants of
the same underlying question remain in the same partition. The split script
uses grouped train/validation/test partitions. The classifier fits its label
encoder on training labels only; the BERTopic dimensionality reducer is also
fitted on training embeddings only. These controls prevent common evaluation
leakage. Inspect class coverage in each split before training; a class absent
from training is a data-design issue, not a reason to fit preprocessing on the
held-out labels.

## Group IDs and split integrity
Add a `question_group_id` column before creating paraphrases. Give the original question and all its paraphrases the same group ID (for example, `PG_ADMISSION_01`). The split script keeps each group in one partition. If no group ID is supplied, each row is treated as a separate question; this fallback is not sufficient once paraphrases have been added. Reviewers should approve the meaning and Hausa wording of every individual variant.

## Minimum evidence before model comparison
A technically successful run is not automatically a meaningful experiment. Inspect the number of examples per intent in train, validation and test. Every test class must also occur in training. If a class has only one or two reviewed examples, collect more data or report that class-level evaluation is not reliable. Do not solve class imbalance by copying rows across partitions.
