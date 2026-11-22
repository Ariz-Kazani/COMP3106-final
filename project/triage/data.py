from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

HERE = Path(__file__).resolve().parent.parent
DATA_CSV = HERE / "data" / "incidents.csv"
RESULTS_DIR = HERE / "results"
SEED = 42
LABELS = ("urgent", "non_urgent")

STOP_WORDS = sorted(ENGLISH_STOP_WORDS - {"no", "not", "nor", "never", "none", "nothing", "cannot"})


def load_data(path=DATA_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).dropna(subset=["text", "label"]).reset_index(drop=True)
    assert df["id"].is_unique and set(df["label"]) <= set(LABELS)
    return df


def make_vectorizer(**kw):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, **kw)
