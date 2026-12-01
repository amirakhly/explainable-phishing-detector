from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

IN_PATH = Path("data/processed/cleaned_emails.csv")
MODEL_DIR = Path("models")

def train_linear_svm(in_path: Path, model_dir: Path) -> None:
    df = pd.read_csv(in_path)
    df = df.dropna(subset=["clean_text", "phishing_label"]).copy()
    df["clean_text"] = df["clean_text"].astype(str)
    df["phishing_label"] = df["phishing_label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["phishing_label"],
        test_size=0.2,
        random_state=42,
        stratify=df["phishing_label"],
    )

    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    print("Fitting TF-IDF vectorizer for Linear SVM...")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training LinearSVC baseline...")
    svm_clf = LinearSVC(random_state=42)
    svm_clf.fit(X_train_vec, y_train)

    y_pred = svm_clf.predict(X_test_vec)

    print("\n=== Test Set Evaluation (Linear SVM) ===")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(svm_clf, model_dir / "linear_svm_phishing_model.joblib")
    print(f"\nSaved Linear SVM model to: {model_dir / 'linear_svm_phishing_model.joblib'}")

if __name__ == "__main__":
    train_linear_svm(IN_PATH, MODEL_DIR)
