from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_CSV = Path(__file__).resolve().parent / "data" / "incidents.csv"
HF_DATASET = "spikecodes/911-call-transcripts"
COLUMNS = ["id", "text", "label", "source", "is_synthetic"]


def caller_text(messages):
    return " ".join(m["content"].strip() for m in messages if m["role"] == "user")


def download():
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, split="train")
    rows = [{"id": f"call_{i:04d}", "label": "", "source": "hf", "is_synthetic": 0,
             "text": caller_text(r["messages"])}
            for i, r in enumerate(ds)]
    DATA_CSV.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows)[COLUMNS].to_csv(DATA_CSV, index=False, lineterminator="\n")
    print(f"Saved {len(rows)} unlabelled calls to {DATA_CSV}.")


def make_splits(df, seed=42):
    strata = df["label"] + "|" + df["source"]
    tr, rest = train_test_split(df, test_size=0.30, stratify=strata, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest["label"] + "|" + rest["source"], random_state=seed)
    return tr, va, te


if __name__ == "__main__":
    if not DATA_CSV.exists():
        download()
    else:
        df = pd.read_csv(DATA_CSV, dtype=str).dropna(subset=["text", "label"])
        print(f"Loaded {len(df)} labelled rows.")
