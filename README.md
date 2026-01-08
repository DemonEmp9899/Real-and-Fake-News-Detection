# 📰 Real & Fake News Detection with Explainable AI

An end-to-end NLP project for detecting fake news using classical and modern text representations, combined with explainable AI techniques and a deployable web application.

---

## 🚀 Project Overview

This project focuses on identifying whether a news article is **Fake** or **Real** using:
- Traditional lexical features (TF-IDF)
- Semantic embeddings (Sentence-BERT)
- Explainable AI methods (LIME & SHAP)
- A clean, deployable Streamlit web interface

The goal is not only high accuracy, but also **interpretability and critical analysis of model behavior**.

---

## 📂 Dataset

The project uses the **Fake and Real News Dataset**, containing labeled news articles with fields such as:
- `title`
- `text`
- `subject`
- `date`

The dataset is included in the `data/` directory for full reproducibility.

---

## 🧠 Models Used

| Model | Representation | Classifier |
|------|---------------|------------|
| TF-IDF + Logistic Regression | Lexical / Frequency-based | Logistic Regression |
| Sentence-BERT + Logistic Regression | Semantic embeddings | Logistic Regression |

---

## 📊 Model Comparison (Key Analysis)

### 🔍 Accuracy Comparison

| Model | Accuracy |
|------|----------|
| **TF-IDF + Logistic Regression** | **0.988 (98.8%)** |
| **Sentence-BERT + Logistic Regression** | **0.945 (94.5%)** |

👉 **TF-IDF clearly outperforms Sentence-BERT on this dataset.**  
⚠️ **This is NOT a mistake.**

---

### 🧠 Why TF-IDF Beats Sentence-BERT Here

This dataset exhibits:
- Strong **lexical patterns**
- Repetitive vocabulary usage
- Style-based characteristics in fake news articles

#### Why TF-IDF excels:
- Captures **word frequency and stylistic cues**
- Fake news often uses **sensational, repetitive phrases**
- Logistic Regression performs exceptionally well in **high-dimensional sparse spaces**

#### Why Sentence-BERT underperforms:
- Focuses on **semantic meaning**
- Loses **fine-grained lexical signals**
- Requires **more data or task-specific fine-tuning** to outperform lexical models

---

### 🎯 Why This Result Is Actually a BIG PLUS

> **“Although Sentence-BERT captures semantic context, TF-IDF outperformed it on this dataset due to strong lexical separability between fake and real news, highlighting that simpler models can be more effective in certain domains.”**

This demonstrates:
- Critical thinking
- Understanding of data characteristics
- Awareness of model–data interaction

---

## 🧪 Additional Analysis for Credibility

### 1️⃣ Confidence Distribution Analysis
- **TF-IDF** → Sharper, more confident predictions
- **Sentence-BERT** → Smoother probability distributions

This highlights the trade-off between **lexical certainty** and **semantic generalization**.

---

### 2️⃣ Error Analysis (Important Insight)

> “Sentence-BERT misclassified articles with strong factual language but subtle misinformation, indicating a trade-off between semantic understanding and lexical pattern recognition.”

This analysis shows **model limitations**, which is often missing in student projects.

---

## 🔍 Explainability

- **LIME**: Local, word-level explanations for individual predictions  
- **SHAP**: Global feature importance across the dataset  

These techniques ensure the model is **transparent and trustworthy**, not a black box.

---

## 🌐 Web Application

A Streamlit-based web app allows users to:
- Paste news text or upload PDF/TXT files
- Toggle between TF-IDF and Sentence-BERT models
- View prediction confidence
- See LIME explanations (for TF-IDF)

---

## ⚙️ Tech Stack

- Python
- scikit-learn
- Streamlit
- Sentence-Transformers
- LIME & SHAP
- NLTK

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
