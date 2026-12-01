from pathlib import Path
import re
import pandas as pd

IN_PATH = Path("data/processed/unified_emails.csv")
OUT_CLEAN_PATH = Path("data/processed/cleaned_emails.csv")

def clean_text_for_nlp(text: str) -> str:
    text = str(text)
    # Remove HTML tags while keeping readable text
    text = re.sub(r"<[^>]+>", " ", text)
    # Normalize URLs and emails to tokens rather than deleting everything
    text = re.sub(r"https?://\S+|www\.\S+", " URL_TOKEN ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " EMAIL_TOKEN ", text)
    # Collapse excessive whitespace while preserving line breaks/punctuation signals
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def run_preprocessing_and_eda(in_path: Path, out_clean_path: Path) -> None:
    df = pd.read_csv(in_path)
    df["full_text"] = df["full_text"].fillna("").astype(str)
    df["clean_text"] = df["full_text"].apply(clean_text_for_nlp)

    # Drop rows that became empty after cleaning
    df = df[df["clean_text"].str.len() > 0].copy()

    # Basic length statistics
    df["char_len"] = df["clean_text"].str.len()
    df["word_len"] = df["clean_text"].str.split().str.len()

    print(f"Total rows after cleaning: {len(df)}")
    print("\nWord length summary:")
    print(df["word_len"].describe(percentiles=[0.1, 0.5, 0.9, 0.99]))

    print("\nLabel distribution by source:")
    ct = pd.crosstab(df["source"], df["phishing_label"], margins=True)
    print(ct)

    out_clean_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_clean_path, index=False)
    print(f"\nSaved cleaned dataset to: {out_clean_path}")

if __name__ == "__main__":
    run_preprocessing_and_eda(IN_PATH, OUT_CLEAN_PATH)
