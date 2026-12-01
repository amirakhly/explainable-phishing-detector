# Explainable Phishing Email Detection and Social Engineering Analysis

An NLP and Machine Learning system that detects phishing emails, identifies multi-label social engineering tactics, and provides local feature-attribution explanations using LIME through an interactive Streamlit prototype.

## Project Structure
- `src/build_unified_dataset.py`: Merges raw email corpora into a unified dataset.
- `src/data_audit.py`: Audits dataset schema, missingness, class balance, and source distribution.
- `src/preprocess_and_eda.py`: Cleans email text, prevents leakage, and computes dataset statistics.
- `src/eda_plots.py`: Generates exploratory data analysis visualizations in `reports/figures/`.
- `src/train_baseline.py`: Trains and evaluates the TF-IDF + Logistic Regression phishing classifier (98.84% test accuracy).
- `src/train_svm.py`: Trains and evaluates the TF-IDF + Linear SVM comparison model (99.58% test accuracy).
- `src/prepare_tactic_sample.py` & `src/train_tactics.py`: Prepares the 200-email tactic sample and trains the One-vs-Rest Logistic Regression multi-label classifier across 5 tactics (Macro F1 = 0.7723).
- `src/explainability.py` & `src/source_eval_and_error_analysis.py`: Evaluates cross-source generalization (held-out Nazario), inspects errors/artifacts, and generates LIME explanations.
- `app/streamlit_app.py`: Interactive Streamlit prototype combining classification, tactic detection, and LIME explanations.

## How to Run
1. Install dependencies:
   pip install -r requirements.txt
2. Run the Streamlit demo:
   streamlit run app/streamlit_app.py

## Key Results Summary
- Dataset: 163,942 cleaned English emails merged from multiple corpora.
- Phishing Detection (Random 80/20 Split):
  - Logistic Regression: 98.84% Accuracy, 0.9889 Phishing F1
  - Linear SVM (LinearSVC): 99.58% Accuracy, 0.9960 Phishing F1
- Cross-Source Generalization (Held-Out Nazario): ~84.73% Phishing Recall, highlighting domain shift and corpus-specific artifacts (e.g., enron tokens).
- Social Engineering Tactic Classification (n = 200 subset): 0.7669 Micro F1, 0.7723 Macro F1.

## Limitations & Disclaimer
- English subject and body text only (no attachment, malware, or live URL analysis).
- LIME highlights influential lexical features and does not serve as standalone proof of a social engineering tactic.