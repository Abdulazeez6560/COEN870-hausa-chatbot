# COEN870 Hausa Chatbot — Experiment Readiness Report
**Date:** 17 December 2026

## Current dataset snapshot
- Total records: **50**
- Non-empty reviewed Hausa questions: **29**
- Non-empty Hausa reference answers: **29**
- Supported records with a non-empty answer: **29**
- Unsupported test records: **20**
- Rows marked exactly `REVIEWED` under the current project protocol: **3**

## Review status counts
- `USER_APPROVED_16-12-2026; INDEPENDENT_HAUSA_REVIEW_PENDING`: 26
- `DRAFT_TRANSLATION_REVIEW_REQUIRED`: 21
- `REVIEWED`: 3

## Evidence status counts
- `supported`: 29
- `unsupported_test`: 20
- `requires_source_verification`: 1

## Intent-label counts
- `out_of_scope_or_unverified`: 20
- `examination_management`: 10
- `staff_administration`: 9
- `postgraduate_registration`: 6
- `postgraduate_admission`: 4
- `academic_transcripts`: 1

## Experiment decision
**Model training is not started.** The starter's `EXPERIMENT_PROTOCOL.md` and `prepare_hausa_dataset.py` require eligible examples to be marked `REVIEWED`. User-approved rows currently carry an explicit `INDEPENDENT_HAUSA_REVIEW_PENDING` status. They must not be silently converted to independently reviewed data.

Only 3 rows currently meet the exact `REVIEWED` status gate. That is not enough to support the planned grouped train/validation/test split or a defensible SVM/FastKAN comparison. The preparation script should therefore not be bypassed.

## Outstanding checks
1. Obtain an independent Hausa-language review for user-approved questions and answers.
2. Complete remaining draft Hausa translations, including the outstanding C and staff records.
3. Verify handbook evidence for each supported answer; source-audit status must remain separate from linguistic approval.
4. Keep unsupported examples answerless and reserved for abstention evaluation.
5. Keep S09 unresolved: evidence status is `requires_source_verification` and the Hausa reference answer is blank. Do not invent an answer.
6. After review, create grouped splits by question family and check that every class has enough examples in train, validation and test before training.

## Important separation
- User approval of wording is recorded as user approval.
- Independent Hausa linguistic validation is still pending for those rows.
- Source verification is a separate evidence check.
- The prior COEN872 English benchmark is not a Hausa COEN870 result and must not be used as one.

## Files included in this preparation package
- `data/dataset/COEN870_Hausa_Dataset_Reviewed_17-12-2026.csv`
- `docs/COEN870_Hausa_Human_Review_Workbook_Reviewed_17-12-2026.xlsx`
- Existing starter source code, experiment protocol, and implementation documentation.
