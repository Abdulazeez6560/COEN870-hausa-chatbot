# COEN870 experiment readiness check — 17 December 2026

The preparation script was corrected to read the frozen active dataset included in this package: `data/dataset/COEN870_Hausa_Dataset_Reviewed_17-12-2026.csv`. The file contains 49 active records; excluded record S09 is not present.

The readiness check ran successfully. It found only three rows with exact `review_status == REVIEWED` (S02, S07, C050). Their separate answer-review statuses still indicate `INDEPENDENT_HAUSA_REVIEW_PENDING`; they are not eligible as independently reviewed Hausa reference-answer examples.

Only three distinct reviewed question groups are available, below the preparation script's minimum of five for a grouped split. No train/validation/test splits were created. The supported QA set is not eligible for answer-generation evaluation under the separate answer-review gate.

**Decision:** Do not train SVM or FastKAN and do not report accuracy, F1, or other model metrics. This package contains experiment code and a readiness check, not completed experiments. Continue independent, record-level Hausa review and source verification, then rerun the preparation script.

This check does not establish that the complete Hausa chatbot interface, eight-slide report, or five-minute presentation is submission-ready.
