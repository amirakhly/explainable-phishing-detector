from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

DATA_PATH = Path("data/processed/cleaned_emails.csv")
TACTICS_PATH = Path("data/processed/tactic_annotated_200.csv")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["clean_text", "phishing_label"]).copy()
df["phishing_label"] = df["phishing_label"].astype(int)
df["word_count"] = df["clean_text"].astype(str).str.split().str.len()

# 1. Class Distribution
plt.figure(figsize=(6, 4))
counts = df["phishing_label"].value_counts().sort_index()
plt.bar(["Legitimate (0)", "Phishing (1)"], counts.values, color=["#2b5c8f", "#c0392b"])
plt.title("Overall Class Distribution (N = 163,942)")
plt.ylabel("Number of Emails")
for i, v in enumerate(counts.values):
    plt.text(i, v + 1500, f"{v:,}", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "1_class_distribution.png", dpi=200)
plt.close()

# 2. Source Breakdown by Class
plt.figure(figsize=(9, 4.5))
src_ct = pd.crosstab(df["source"], df["phishing_label"])
src_ct.plot(kind="bar", stacked=True, color=["#2b5c8f", "#c0392b"], ax=plt.gca())
plt.title("Email Counts by Dataset Source and Class")
plt.xlabel("Source Corpus")
plt.ylabel("Email Count")
plt.legend(["Legitimate (0)", "Phishing (1)"])
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(FIG_DIR / "2_source_distribution.png", dpi=200)
plt.close()

# 3. Tactic Distribution in Annotated Subset
if TACTICS_PATH.exists():
    tdf = pd.read_csv(TACTICS_PATH)
    tcols = [
        "tactic_urgency",
        "tactic_fear_threat",
        "tactic_impersonation",
        "tactic_reward_offer",
        "tactic_credential_request",
    ]
    t_sums = tdf[tcols].sum().sort_values(ascending=True)
    plt.figure(figsize=(7.5, 4))
    plt.barh(t_sums.index, t_sums.values, color="#34495e")
    plt.title("Social Engineering Tactic Counts (n = 200 Annotated Phishing Subset)")
    plt.xlabel("Positive Email Count")
    for i, v in enumerate(t_sums.values):
        plt.text(v + 2, i, str(int(v)), va="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "3_tactic_distribution.png", dpi=200)
    plt.close()

print("Saved EDA figures to:", FIG_DIR)
print("Summary stats (word count):")
print(df.groupby("phishing_label")["word_count"].describe().round(2))
