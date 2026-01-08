import streamlit as st
import pickle
import numpy as np
from lime.lime_text import LimeTextExplainer
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# ---------------- LOAD MODELS ----------------
with open("model_tfidf.pkl", "rb") as f:
    model_tfidf = pickle.load(f)

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("model_bert.pkl", "rb") as f:
    model_bert = pickle.load(f)

sbert_model = SentenceTransformer("all-MiniLM-L6-v2")

class_names = ["Fake", "Real"]

# ---------------- FUNCTIONS ----------------
def predict_tfidf(texts):
    X = tfidf.transform(texts)
    return model_tfidf.predict_proba(X)

def predict_bert(texts):
    emb = sbert_model.encode(texts)
    return model_bert.predict_proba(emb)

def read_pdf(file):
    reader = PdfReader(file)
    return " ".join(page.extract_text() for page in reader.pages)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
}
.card {
    background-color: #161b22;
    padding: 25px;
    border-radius: 12px;
    margin-top: 20px;
}
.badge {
    padding: 6px 14px;
    border-radius: 20px;
    font-weight: bold;
    display: inline-block;
}
.fake {
    background-color: #ff4b4b;
    color: white;
}
.real {
    background-color: #2ecc71;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- UI ----------------
st.title("📰 Fake News Detection System")
st.write("AI-powered fake news detection with **Explainable NLP**")

st.markdown('<div class="card">', unsafe_allow_html=True)

# Model selector
model_choice = st.radio(
    "Choose Model",
    ["TF-IDF (Explainable)", "Sentence-BERT (Semantic)"],
    horizontal=True
)

# Text input
text_input = st.text_area(
    "Paste news article",
    height=220,
    placeholder="Paste full news article here..."
)

# File upload
uploaded_file = st.file_uploader(
    "Or upload a file (PDF / TXT)",
    type=["pdf", "txt"]
)

if uploaded_file:
    if uploaded_file.type == "application/pdf":
        text_input = read_pdf(uploaded_file)
    else:
        text_input = uploaded_file.read().decode("utf-8")

# Analyze button
if st.button("🔍 Analyze News"):
    if len(text_input.strip()) < 100:
        st.warning("Please provide a longer news article.")
    else:
        if model_choice.startswith("TF-IDF"):
            probs = predict_tfidf([text_input])[0]
            pred = np.argmax(probs)
        else:
            probs = predict_bert([text_input])[0]
            pred = np.argmax(probs)

        label = class_names[pred]
        confidence = probs[pred]

        badge_class = "fake" if label == "Fake" else "real"

        st.markdown(
            f"<span class='badge {badge_class}'>{label} ({confidence:.2f})</span>",
            unsafe_allow_html=True
        )

        # LIME only for TF-IDF
        if model_choice.startswith("TF-IDF"):
            st.subheader("🔍 Explanation (LIME)")
            explainer = LimeTextExplainer(class_names=class_names)
            exp = explainer.explain_instance(
                text_input,
                predict_tfidf,
                num_features=10
            )
            st.components.v1.html(exp.as_html(), height=800, scrolling=True)

st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
st.caption("Built with NLP, Logistic Regression, LIME & Sentence-BERT")
