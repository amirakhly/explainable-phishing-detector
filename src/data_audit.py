from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")

def audit_csv_files(raw_dir: Path) -> None:
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {raw_dir}")
        return

    for file_path in csv_files:
        print("=" * 60)
        print(f"File: {file_path.name} ({file_path.stat().st_size / (1024 * 1024):.2f} MB)")
        df = pd.read_csv(file_path, low_memory=False)
        print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
        print(f"Columns: {list(df.columns)}")
        print(f"Duplicate rows: {df.duplicated().sum()}")
        print("Missing values per column:")
        missing = df.isna().sum()
        print(missing[missing > 0] if (missing > 0).any() else "None")

        for col in df.columns:
            if any(k in col.lower() for k in ["label", "class", "target", "type", "spam", "phish"]):
                print(f"Value counts for '{col}':")
                print(df[col].value_counts(dropna=False).head(10))

if __name__ == "__main__":
    audit_csv_files(RAW_DIR)
