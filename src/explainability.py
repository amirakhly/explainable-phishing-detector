from pathlib import Path
import joblib
from lime.lime_text import LimeTextExplainer
import numpy as np

MODEL_DIR = Path("models")
VEC_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
CLF_PATH = MODEL_DIR / "logreg_phishing_model.joblib"

def explain_email(text: str, top_k: int = 8) -> None:
    vectorizer = joblib.load(VEC_PATH)
    clf = joblib.load(CLF_PATH)

    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = clf.coef_[0]

    top_phish_idx = np.argsort(coefs)[-top_k:][::-1]
    top_legit_idx = np.argsort(coefs)[:top_k]

    print("=== Top Global Indicators for Phishing (1) ===")
    for feat, weight in zip(feature_names[top_phish_idx], coefs[top_phish_idx]):
        print(f"  {feat:<25} weight={weight:.4f}")

    print("\n=== Top Global Indicators for Legitimate (0) ===")
    for feat, weight in zip(feature_names[top_legit_idx], coefs[top_legit_idx]):
        print(f"  {feat:<25} weight={weight:.4f}")

    def predict_proba_fn(texts):
        vec = vectorizer.transform(texts)
        return clf.predict_proba(vec)

    pred_proba = predict_proba_fn([text])[0]
    pred_label = int(np.argmax(pred_proba))

    explainer = LimeTextExplainer(class_names=["Legitimate (0)", "Phishing (1)"])
    exp = explainer.explain_instance(text, predict_proba_fn, num_features=top_k, num_samples=1000)

    print("\n=== Single Email Prediction & LIME Explanation ===")
    print(f"Predicted class: {'Phishing (1)' if pred_label == 1 else 'Legitimate (0)'}")
    print(f"Model probability [Legit, Phishing]: [{pred_proba[0]:.4f}, {pred_proba[1]:.4f}]")
    print("Note: LIME highlights influential features, not standalone proof of a social-engineering tactic.")
    print("Top LIME local features:")
    for term, score in exp.as_list():
        print(f"  {term:<30} impact={score:+.4f}")

if __name__ == "__main__":
    sample_email = (
        "Subject: Urgent Account Verification Required\n"
        "Your account will be suspended within 24 hours unless you verify your password "
        "and security details immediately at URL_TOKEN."
    )
    explain_email(sample_email, top_k=8)
