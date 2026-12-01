from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/unified_emails.csv")

def clean_str(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()

def build_unified_dataset(raw_dir: Path, out_path: Path) -> None:
    frames = []
    csv_files = sorted(raw_dir.glob("*.csv"))

    for file_path in csv_files:
        source_name = file_path.stem
        df = pd.read_csv(file_path, low_memory=False)

        if "text_combined" in df.columns:
            subject = pd.Series([""] * len(df), index=df.index)
            body = clean_str(df["text_combined"])
        else:
            subject = clean_str(df["subject"]) if "subject" in df.columns else pd.Series([""] * len(df), index=df.index)
            body = clean_str(df["body"]) if "body" in df.columns else pd.Series([""] * len(df), index=df.index)

        label = pd.to_numeric(df["label"], errors="coerce")

        part = pd.DataFrame({
            "email_id": [f"{source_name.lower()}_{i}" for i in range(len(df))],
            "source": source_name,
            "subject": subject,
            "body": body,
            "phishing_label": label,
        })
        frames.append(part)

    combined = pd.concat(frames, ignore_index=True)
    print(f"Total rows before cleaning: {len(combined)}")

    combined = combined.dropna(subset=["phishing_label"]).copy()
    combined["phishing_label"] = combined["phishing_label"].astype(int)

    combined["full_text"] = (combined["subject"] + "\n" + combined["body"]).str.strip()
    combined = combined[combined["full_text"].str.len() > 0].copy()
    print(f"Rows with non-empty text & valid label: {len(combined)}")

    before_dedup = len(combined)
    combined["_norm_key"] = combined["full_text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    combined = combined.drop_duplicates(subset=["_norm_key"], keep="first").drop(columns=["_norm_key"])
    print(f"Removed exact/whitespace duplicates: {before_dedup - len(combined)}")
    print(f"Final unified rows: {len(combined)}")

    print("\nFinal label distribution:")
    print(combined["phishing_label"].value_counts())

    print("\nRows per source:")
    print(combined["source"].value_counts())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)
    print(f"\nSaved unified dataset to: {out_path}")

if __name__ == "__main__":
    build_unified_dataset(RAW_DIR, OUT_PATH)
