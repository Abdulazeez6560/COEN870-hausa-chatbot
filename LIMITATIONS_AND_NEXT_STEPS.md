# Limitations and next steps

## Current limitations
1. Only one retrieval baseline is implemented in the Hausa-facing app.
2. The dataset has only three records with exact `REVIEWED` status; it is not ready for a defensible supervised intent classification split.
3. Independent Hausa linguistic review remains pending for 26 user-approved supported records.
4. The 20 unsupported examples are abstention tests, not training answers.
5. The similarity threshold of 0.45 is provisional and uncalibrated.
6. No SVM/FastKAN classifier metrics or three-technique feature comparison results are available.
7. The app retrieves stored answers and is not a generative RAG system.

## Recommended next steps
1. Complete record-by-record Hausa question and answer review with a competent independent Hausa reviewer.
2. Verify every supported answer against the printed handbook source and record the evidence.
3. Once enough supported examples pass the agreed review gate, split by base question/topic to prevent paraphrase leakage.
4. Run the required feature/representation comparisons and at least two classifier comparisons, recording actual package versions, seeds, hardware, commands and raw outputs.
5. Calibrate the abstention threshold on validation data and evaluate on a held-out test set.
6. Conduct usability testing with Hausa-speaking students and staff.
7. Confirm all changing administrative information with the relevant university office before deployment.
