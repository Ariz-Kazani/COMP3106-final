"""Build or check data/incidents.csv.

If the file is missing, download the Hugging Face transcripts (needs `pip install datasets`) and
save the caller turns with empty labels for hand labelling (docs/urgency_labeling_guidelines.md).
Otherwise, print what the labelled file contains.
"""

import pandas as pd

import triage as T

HF_DATASET = "spikecodes/911-call-transcripts"
COLUMNS = ["id", "text", "label", "source", "is_synthetic"]


def caller_text(messages):
    """Join the caller's turns."""
    return " ".join(m["content"].strip() for m in messages if m["role"] == "user")


def download():
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, split="train")
    rows = [{"id": f"call_{i:04d}", "label": "", "source": "hf", "is_synthetic": 0,
             "text": caller_text(r["messages"])}
            for i, r in enumerate(ds)]
    T.DATA_CSV.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows)[COLUMNS].to_csv(
        T.DATA_CSV, index=False, lineterminator="\n")
    print(f"Saved {len(rows)} unlabelled calls to {T.DATA_CSV}. Label them, then add synthetic rows.")


if __name__ == "__main__":
    if not T.DATA_CSV.exists():
        download()
    else:
        df = T.load_data()
        print(pd.crosstab(df.source, df.label, margins=True))
