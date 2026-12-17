"""Hausa university-administration FAQ prototype.

Run from this directory with: streamlit run app.py
This is dataset-backed retrieval, not a generative RAG system or a trained classifier.
"""
from pathlib import Path
import unicodedata
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "dataset" / "COEN870_Hausa_Dataset_Reviewed_17-12-2026.csv"

def norm(value):
    return unicodedata.normalize("NFC", str(value or "")).strip().lower()

@st.cache_data
def load_data():
    df = pd.read_csv(DATA, keep_default_na=False)
    df["evidence_status"] = df["evidence_status"].astype(str).str.strip().str.lower()
    df["question_for_search"] = df["hausa_question_reviewed"].where(
        df["hausa_question_reviewed"].astype(str).str.strip() != "",
        df["hausa_question_translation"]
    )
    supported = df[
        (df["evidence_status"] == "supported")
        & (df["hausa_reference_answer"].astype(str).str.strip() != "")
        & (df["question_for_search"].astype(str).str.strip() != "")
    ].copy()
    return df, supported

@st.cache_resource
def build_index(questions):
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5),
        sublinear_tf=True, norm="l2", strip_accents=None
    )
    matrix = vectorizer.fit_transform([norm(q) for q in questions])
    return vectorizer, matrix

st.set_page_config(page_title="Mataimakin Gudanarwa na Jami'a", page_icon="📚", layout="centered")
st.title("Mataimakin Bayanin Gudanarwa na Jami’a")
st.caption("Samfurin binciken tambayoyi da amsoshi daga Kundin Tsarin Gudanarwa na Jami’ar Ahmadu Bello.")
st.warning(
    "Wannan samfurin gwaji ne. Ba hukuma ba ne, kuma ba ya maye gurbin shawarar sashen jami’a. "
    "Wasu fassarar Hausa har yanzu suna jiran tantancewar ƙwararren mai nazarin Hausa. "
    "A tabbatar da muhimman bayanai da ofishin da ya dace."
)

try:
    all_rows, qa = load_data()
    if qa.empty:
        st.error("Ba a samu amsoshin da aka tabbatar da hujjar tushe ba.")
        st.stop()
    vectorizer, matrix = build_index(tuple(qa["question_for_search"].tolist()))
except Exception as exc:
    st.error(f"An samu matsala wajen loda bayanan: {exc}")
    st.stop()

st.subheader("Yi tambaya")
question = st.text_input(
    "Rubuta tambayarka da Hausa:",
    placeholder="Misali: Yaushe ya kamata a tabbatar da karɓar ƙorafi?"
)
threshold = 0.45
st.caption("Binciken yana amfani da kamanceceniya ta TF-IDF. Ƙimar kamanceceniya ba yiwuwar amsa ba ce; iyakar dakatarwa ta gwaji ce, ba a daidaita ta da bayanan gwaji ba.")

if question.strip():
    qv = vectorizer.transform([norm(question)])
    scores = cosine_similarity(qv, matrix).ravel()
    best_idx = int(scores.argmax())
    best_score = float(scores[best_idx])
    best = qa.iloc[best_idx]
    if best_score < threshold:
        st.error("Ban sami amsar da ta dace a cikin bayanan da aka tanada ba. Don Allah a tuntubi ofishin jami’ar da ya dace.")
        st.caption(f"Mafi kusancin sakamako: {best_score:.3f} (ƙasa da iyakar gwaji ta {threshold:.2f}).")
    else:
        st.success("An samu amsar da ta fi kusanci a cikin bayanan.")
        st.markdown("**Amsa:**")
        st.write(best["hausa_reference_answer"])
        st.markdown("**Tambayar da ta fi kusanci:**")
        st.write(best["question_for_search"])
        st.caption(
            f"ID: {best['id']} · Shafin littafi: {best['printed_page']} · "
            f"Kamanceceniya: {best_score:.3f}"
        )
        st.info("A lura: sakamakon bincike ne daga bayanan da aka tanada; ba tabbacin cewa amsar ta dace da kowace tambaya ba.")

with st.expander("Misalan tambayoyi"):
    st.markdown(
        "- Yaushe ya kamata a tabbatar da karɓar ƙorafi?\n"
        "- Sunayen malamai nawa ake buƙata ga mai neman karatun digiri na gaba?\n"
        "- Yaushe ake sa ran a shirya takardar shaidar karatu?\n"
        "- Sau nawa ne ɗalibin PhD zai iya samun ƙarin wa’adin rajista?"
    )
with st.expander("Game da wannan samfurin"):
    st.write(
        f"An ɗora bayanan tambayoyi {len(qa)} masu amsoshi da hujjar tushe. "
        "Ana amfani da TF-IDF na haruffa (n-gram 2 zuwa 5) wajen nemo tambayar da ta fi kama. "
        "Babu ƙirƙirar amsa ta babban samfurin harshe, babu horar da classifier, kuma babu "
        "sakamakon gwajin aiki da ake ikirarin an samu."
    )
