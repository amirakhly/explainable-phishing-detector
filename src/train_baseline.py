from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

IN_PATH = Path("data/processed/cleaned_emails.csv")
MODEL_DIR = Path("models")

def train_baseline(in_path: Path, model_dir: Path) -> None:
    df = pd.read_csv(in_path)
    df = df.dropna(subset=["clean_text", "phishing_label"]).copy()
    df["clean_text"] = df["clean_text"].astype(str)
    df["phishing_label"] = df["phishing_label"].astype(int)

    X = df["clean_text"]
    y = df["phishing_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    print("Fitting TF-IDF vectorizer...")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression baseline...")
    clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)
    y_proba = clf.predict_proba(X_test_vec)[:, 1]

    print("\n=== Test Set Evaluation (Logistic Regression) ===")
    print(classification_report(y_test, y_pred, digits=4))
    print("ROC-AUC:", round(roc_auc_score(y_test, y_proba), 4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")
    joblib.dump(clf, model_dir / "logreg_phishing_model.joblib")
    print(f"\nSaved vectorizer and model to: {model_dir}")

if __name__ == "__main__":
    train_baseline(IN_PATH, MODEL_DIR)