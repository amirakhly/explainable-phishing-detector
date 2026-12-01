from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

IN_PATH = Path("data/processed/cleaned_emails.csv")
HELD_OUT_SOURCE = "Nazario"

def evaluate_held_out_source(in_path: Path, held_out_source: str) -> None:
    df = pd.read_csv(in_path)
    df = df.dropna(subset=["clean_text", "phishing_label", "source"]).copy()
    df["clean_text"] = df["clean_text"].astype(str)
    df["phishing_label"] = df["phishing_label"].astype(int)

    train_df = df[df["source"] != held_out_source].copy()
    test_df = df[df["source"] == held_out_source].copy()

    # Also split non-held-out data to check normal vs held-out generalization
    X_tr, X_va, y_tr, y_va = train_test_split(
        train_df["clean_text"],
        train_df["phishing_label"],
        test_size=0.2,
        random_state=42,
        stratify=train_df["phishing_label"],
    )

    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_tr_vec = vectorizer.fit_transform(X_tr)
    X_va_vec = vectorizer.transform(X_va)
    X_ho_vec = vectorizer.transform(test_df["clean_text"])

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_tr_vec, y_tr)

    va_pred = clf.predict(X_va_vec)
    ho_pred = clf.predict(X_ho_vec)

    print("=== Validation (Excluding Held-Out Source) ===")
    print(classification_report(y_va, va_pred, digits=4))

    print(f"=== Held-Out Source Evaluation: {held_out_source} ===")
    print(classification_report(test_df["phishing_label"], ho_pred, digits=4, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(test_df["phishing_label"], ho_pred, labels=[0, 1]))

    # Inspect sample errors on validation set
    va_eval = pd.DataFrame({
        "source": train_df.loc[X_va.index, "source"].values,
        "text": X_va.values,
        "y_true": y_va.values,
        "y_pred": va_pred,
    })
    fps = va_eval[(va_eval["y_true"] == 0) & (va_eval["y_pred"] == 1)].head(3)
    fns = va_eval[(va_eval["y_true"] == 1) & (va_eval["y_pred"] == 0)].head(3)

    print("\n--- Sample False Positives (Legitimate predicted as Phishing) ---")
    for _, row in fps.iterrows():
        print(f"[{row['source']}] {row['text'][:200].replace(chr(10), ' ')}...")

    print("\n--- Sample False Negatives (Phishing predicted as Legitimate) ---")
    for _, row in fns.iterrows():
        print(f"[{row['source']}] {row['text'][:200].replace(chr(10), ' ')}...")

if __name__ == "__main__":
    evaluate_held_out_source(IN_PATH, HELD_OUT_SOURCE)
