# Run guide

## Requirements
- Python 3.10 or 3.11
- Internet access for the first installation of packages
- The CSV included in `data/dataset/`

## Install and launch

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate
```

Install and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Open it in a browser.

## Quick smoke checks
1. Ask: `Yaushe ya kamata a tabbatar da karɓar ƙorafi?`
2. Confirm that the answer refers to five working days and cites printed page 67 for S07.
3. Ask an unsupported question such as: `Menene kalmar sirrin Wi-Fi ta jami’a?`
4. Confirm that the app abstains rather than inventing an answer.

The exact retrieval outcome depends on the TF-IDF similarity score and the provisional threshold. The threshold has not been calibrated; if a test question is not retrieved, record that honestly rather than changing the threshold to force a desired answer.

## Troubleshooting
- Run commands from the extracted `COEN870_Hausa_Chatbot_Starter` directory.
- If `ModuleNotFoundError` appears, activate the environment and run `pip install -r requirements.txt` again.
- If the CSV cannot be found, confirm that `data/dataset/COEN870_Hausa_Dataset_Reviewed_17-12-2026.csv` exists.
