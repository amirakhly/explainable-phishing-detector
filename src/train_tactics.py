from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier

ANNOTATED_CANDIDATES = [
    Path("data/processed/tactic_annotated_200.csv"),
    Path("data/processed/tactic_annotation_sample.csv"),
]
MODEL_DIR = Path("models")
OUT_MODEL_PATH = MODEL_DIR / "tactics_classifier.joblib"

TACTIC_COLS = [
    "tactic_urgency",
    "tactic_fear_threat",
    "tactic_impersonation",
    "tactic_reward_offer",
    "tactic_credential_request",
]

def resolve_input_path() -> Path:
    for p in ANNOTATED_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("No tactic annotation CSV found in data/processed/.")

def prepare_tactic_data(df: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    text_col = "clean_text" if "clean_text" in df.columns else "body"
    work = df.copy()
    work[text_col] = work[text_col].fillna("").astype(str).str.strip()
    work = work[work[text_col].str.len() > 0].copy()

    for col in TACTIC_COLS:
        if col not in work.columns:
            raise ValueError(f"Missing required column: {col}")
        work[col] = pd.to_numeric(work[col], errors="coerce")

    incomplete_mask = work[TACTIC_COLS].isna().any(axis=1)
    if incomplete_mask.any():
        bad_count = int(incomplete_mask.sum())
        raise ValueError(
            f"Found {bad_count} rows with missing/non-numeric tactic labels in {TACTIC_COLS}. "
            "Complete manual annotation (0 or 1 for every tactic column) before training Model 2."
        )

    y = work[TACTIC_COLS].astype(int).values
    invalid_vals = np.unique(y[(y != 0) & (y != 1)])
    if len(invalid_vals) > 0:
        raise ValueError(f"Tactic labels must be 0 or 1, found invalid values: {invalid_vals}")

    return work[text_col], y

def train_tactics_model() -> None:
    in_path = resolve_input_path()
    print(f"Loading tactic data from: {in_path}")
    df = pd.read_csv(in_path)

    X_text, y = prepare_tactic_data(df)
    print(f"Validated {len(X_text)} annotated rows across {len(TACTIC_COLS)} tactics.")

    pos_counts = y.sum(axis=0)
    print("\nPositive label counts per tactic:")
    for col, cnt in zip(TACTIC_COLS, pos_counts):
        print(f"  {col:<28} {int(cnt)} / {len(X_text)}")

    if len(X_text) < 20:
        raise ValueError("Not enough annotated rows to split and train a reliable model.")

    # Use stratified split on primary tactic if possible, otherwise standard split
    stratify_target = y[:, 0] if np.min(np.bincount(y[:, 0])) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=stratify_target
    )

    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced"))
    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)
    print("\n=== Multi-Label Tactic Evaluation (Test Split) ===")
    print(classification_report(y_test, y_pred, target_names=TACTIC_COLS, zero_division=0, digits=4))
    print("Micro F1:", round(f1_score(y_test, y_pred, average="micro", zero_division=0), 4))
    print("Macro F1:", round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"vectorizer": vectorizer, "classifier": clf, "tactic_cols": TACTIC_COLS},
        OUT_MODEL_PATH,
    )
    print(f"\nSaved tactics model bundle to: {OUT_MODEL_PATH}")

if __name__ == "__main__":
    train_tactics_model()
