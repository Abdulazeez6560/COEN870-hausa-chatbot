# Test report — 17 December 2026

## Static/data checks performed
- Confirmed the active dataset contains 49 rows after excluding S09.
- Confirmed 29 `supported` records and 20 `unsupported_test` records.
- Confirmed three exact `REVIEWED` rows remain; other review statuses were preserved.
- Checked the handbook PDF text for C002: section 10.2(iv) appears on printed page 129 (PDF physical page 143).
- Checked the handbook PDF text for S07: section 6.5(iv) appears on printed page 67 (PDF physical page 81).
- Updated the evidence map and dataset audit fields to match those source passages.

## Prototype implementation checks
- Confirmed the app source uses a character n-gram TF-IDF vectorizer (`char_wb`, 2–5), cosine similarity and a provisional threshold.
- Confirmed the app only retrieves rows marked `supported` with non-empty Hausa answers.
- Confirmed an abstention branch exists for scores below the threshold.
- Confirmed the interface displays the record ID and printed page.

## Not claimed as tested
- A live Streamlit browser session was not launched in this environment.
- No human usability study was performed.
- No classifier training or metric evaluation was performed.
- No comparison of three listed feature techniques or two classifiers was completed.
- The threshold was not calibrated against an independent held-out validation set; 0.45 is a conservative provisional heuristic.

## Overall result
The package passes the stated dataset/page-reference checks and includes a runnable app implementation. Live runtime behaviour should be checked by following `RUN_GUIDE.md` on the submission computer. This report deliberately does not claim runtime or model performance results that were not observed.
