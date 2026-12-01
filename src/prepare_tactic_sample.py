from pathlib import Path
import pandas as pd

IN_PATH = Path("data/processed/cleaned_emails.csv")
OUT_SAMPLE_PATH = Path("data/processed/tactic_annotation_sample.csv")
SAMPLE_SIZE = 200

def prepare_tactic_sample(in_path: Path, out_path: Path, sample_size: int = 200) -> None:
    df = pd.read_csv(in_path)
    phish_df = df[df["phishing_label"] == 1].copy()

    # Keep reasonably readable emails so manual annotation is clear and consistent
    phish_df["word_len"] = phish_df["clean_text"].fillna("").astype(str).str.split().str.len()
    phish_df = phish_df[(phish_df["word_len"] >= 15) & (phish_df["word_len"] <= 600)]

    n = min(sample_size, len(phish_df))
    sample_df = phish_df.sample(n=n, random_state=42)[
        ["email_id", "source", "subject", "body", "clean_text", "phishing_label"]
    ].copy()

    # Multi-label tactic columns (0 or 1 to be filled during manual annotation)
    tactic_cols = [
        "tactic_urgency",
        "tactic_fear_threat",
        "tactic_impersonation",
        "tactic_reward_offer",
        "tactic_credential_request",
    ]
    for col in tactic_cols:
        sample_df[col] = ""

    sample_df["annotator_notes"] = ""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(out_path, index=False)
    print(f"Saved {len(sample_df)} phishing emails for tactic annotation to: {out_path}")

if __name__ == "__main__":
    prepare_tactic_sample(IN_PATH, OUT_SAMPLE_PATH, SAMPLE_SIZE)
