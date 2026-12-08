"""Shared code: data loading, metrics, the screening systems and the CV protocol."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE / "data" / "incidents.csv"
RESULTS_DIR = HERE / "results"
SEED = 42
Z_95 = 1.96  # two-sided 95% normal quantile
URGENT, NON_URGENT, ESCALATE = "URGENT", "NON_URGENT", "ESCALATE"
LABELS = ("urgent", "non_urgent")  # raw values of the label column

# Costs in units of one unnecessary urgent dispatch, fixed before looking at results.
COSTS = {"fn": 10.0, "fp": 1.0, "esc": 0.5}

# sklearn's stop list contains negations, but "not breathing" vs "no injuries" matters.
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - {"no", "not", "nor", "never", "none", "nothing", "cannot"})


def load_data(path=DATA_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).dropna(subset=["text", "label"]).reset_index(drop=True)
    assert df["id"].is_unique and set(df["label"]) <= set(LABELS)
    return df


def make_vectorizer(**kw):
    """Word uni+bigram TF-IDF shared by every text model."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, **kw)


# ---------------------------------------------------------------- metrics

def wilson(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """95% Wilson interval for k/n."""
    if n == 0:
        return math.nan, math.nan
    z2 = z * z
    p, denom = k / n, 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def total_cost(fn, fp, n_esc, costs=COSTS):
    """Expected cost of a set of decisions; works elementwise on arrays."""
    return costs["fn"] * fn + costs["fp"] * fp + costs["esc"] * n_esc


def summarize(y, d, costs=COSTS):
    """Rates over all calls of each true class, so an escalated call never counts as a success.

    Each rate also gets a 95% Wilson interval (keys ending in _lo / _hi).
    """
    y, d = np.asarray(y), np.asarray(d)
    urg, non, esc = y == "urgent", y == "non_urgent", d == ESCALATE
    fn, fp = np.sum(urg & (d == NON_URGENT)), np.sum(non & (d == URGENT))
    counts = {"unsafe_fnr": (fn, urg.sum()),
              "urgent_detection": (np.sum(urg & (d == URGENT)), urg.sum()),
              "non_urgent_recall": (np.sum(non & (d == NON_URGENT)), non.sum()),
              "escalation_rate": (esc.sum(), len(y))}
    out = {"n": len(y), "esc_non_urgent": int(np.sum(non & esc)), "esc_urgent": int(np.sum(urg & esc))}
    for name, (k, n) in counts.items():
        out[name] = k / n if n else math.nan
        out[name + "_lo"], out[name + "_hi"] = wilson(int(k), int(n))
    out["cost_per_call"] = total_cost(fn, fp, esc.sum(), costs) / len(y)
    return out


def best_thresholds(p, y, costs=COSTS, grid=np.round(np.linspace(0, 1, 101), 2)):
    """(t_low, t_high) on p(urgent) minimising total cost; ties go to fewer escalations, then lower t_high."""
    p, urg = np.asarray(p)[:, None], (np.asarray(y) == "urgent")[:, None]
    below = p < grid
    fn = (below & urg).sum(0)           # urgent calls auto-dismissed if t_low = grid[i]
    fp = (~below & ~urg).sum(0)         # non-urgent calls sent as urgent if t_high = grid[j]
    n_below = below.sum(0)
    i, j = np.indices((len(grid), len(grid)))
    n_esc = n_below[j] - n_below[i]     # calls with t_low <= p < t_high
    cost = np.where(j >= i, total_cost(fn[i], fp[j], n_esc, costs), np.inf)
    best = np.lexsort((j.ravel(), n_esc.ravel(), np.round(cost.ravel(), 9)))[0]
    return float(grid[i.ravel()[best]]), float(grid[j.ravel()[best]])


# ---------------------------------------------------------------- systems
# Every system has fit(train_df) and decide(texts) -> URGENT / NON_URGENT / ESCALATE.

def stratified_folds(df, k=5, seed=SEED):
    """Stratified on label x source so every fold keeps the same mix."""
    return StratifiedKFold(k, shuffle=True, random_state=seed).split(df, df["label"] + "|" + df["source"])


class AlwaysUrgent:
    name = "always_urgent"

    def fit(self, df):
        return self

    def decide(self, texts):
        return np.full(len(texts), URGENT, dtype=object)


class LogReg:
    """TF-IDF + logistic regression. With reject=True, two thresholds on p(urgent) are tuned by
    inner CV (HF rows of the training data only) to minimise expected cost, and calls between them
    are escalated to a human (Chow's reject option). Otherwise the threshold is 0.5."""
    MAX_ITER = 5000

    def __init__(self, name, class_weight=None, reject=False, costs=COSTS):
        self.name, self.class_weight, self.reject, self.costs = name, class_weight, reject, costs
        self.t_low = self.t_high = 0.5

    def _fit(self, texts, labels):
        vec = make_vectorizer(sublinear_tf=True, stop_words=STOP_WORDS)
        clf = LogisticRegression(class_weight=self.class_weight, max_iter=self.MAX_ITER)
        return make_pipeline(vec, clf).fit(list(texts), list(labels))

    def fit(self, df):
        df = df.reset_index(drop=True)
        if self.reject:
            p = np.zeros(len(df))
            for tr, va in stratified_folds(df):
                p[va] = self._urgent_proba(self._fit(df.text.iloc[tr], df.label.iloc[tr]), df.text.iloc[va])
            hf = (df.source == "hf").to_numpy()
            self.t_low, self.t_high = best_thresholds(p[hf], df.label[hf], self.costs)
        self.pipe = self._fit(df.text, df.label)
        return self

    @staticmethod
    def _urgent_proba(pipe, texts):
        return pipe.predict_proba(list(texts))[:, list(pipe.classes_).index("urgent")]

    def p_urgent(self, texts):
        return self._urgent_proba(self.pipe, texts)

    def decide(self, texts):
        p = self.p_urgent(texts)
        return np.select([p < self.t_low, p >= self.t_high], [NON_URGENT, URGENT], ESCALATE).astype(object)


class Knn3:
    """Our earlier system: TF-IDF (no stop-word removal) + 3-NN cosine vote. Calls whose mean
    similarity falls below a threshold are escalated; the threshold follows the original rule (lowest
    unsafe FNR with escalation <= 30%, then highest auto-accuracy), now chosen by inner CV."""
    name = "knn3_similarity"
    K = 3
    THRESHOLD_GRID = np.round(np.arange(0, 0.61, 0.02), 2)
    MAX_ESC = 0.3

    def __init__(self, stop_words=None, sublinear_tf=False):
        """Defaults reproduce the original baseline (no stop-word removal, raw tf)."""
        self.stop_words, self.sublinear_tf = stop_words, sublinear_tf

    def build_index(self, texts, labels):
        vec = make_vectorizer(stop_words=self.stop_words, sublinear_tf=self.sublinear_tf)
        nn = NearestNeighbors(n_neighbors=self.K, metric="cosine").fit(vec.fit_transform(list(texts)))
        return vec, nn, np.asarray(labels)

    def neighbours(self, texts, index=None):
        vec, nn, labels = index or self.index
        dist, idx = nn.kneighbors(vec.transform(list(texts)))
        return 1 - dist, idx, (labels[idx] == "urgent").sum(1)

    @staticmethod
    def _decide(sims, votes, t):
        d = np.where(votes >= Knn3.K // 2 + 1, URGENT, NON_URGENT).astype(object)
        d[sims.mean(1) < t] = ESCALATE
        return d

    def fit(self, df):
        df = df.reset_index(drop=True)
        y, sims, votes = df.label.to_numpy(), np.zeros((len(df), self.K)), np.zeros(len(df), int)
        for tr, va in stratified_folds(df):
            index = self.build_index(df.text.iloc[tr], df.label.iloc[tr])
            sims[va], _, votes[va] = self.neighbours(df.text.iloc[va], index)

        def rank(t):
            d = self._decide(sims, votes, t)
            auto = d != ESCALATE
            esc = 1 - auto.mean()
            acc = np.mean((d[auto] == URGENT) == (y[auto] == "urgent")) if auto.any() else 0
            return esc > self.MAX_ESC, np.mean(d[y == "urgent"] == NON_URGENT), -acc, esc

        self.threshold = min(self.THRESHOLD_GRID, key=rank)
        self.index = self.build_index(df.text, df.label)
        return self

    def decide(self, texts):
        sims, _, votes = self.neighbours(texts)
        return self._decide(sims, votes, self.threshold)


def systems(costs=COSTS):
    return [
        AlwaysUrgent(),
        Knn3(),
        LogReg("logreg"),
        LogReg("logreg_balanced", "balanced"),
        LogReg("logreg_cost_reject", "balanced", reject=True, costs=costs),
    ]


# ---------------------------------------------------------------- validation

def cross_validate(df, system, train_on_synthetic=True):
    """Out-of-fold decisions and p(urgent) for every row: each row is predicted once by a model
    that never saw it. Score only the HF rows; synthetic rows are training data, not test data."""
    df = df.reset_index(drop=True)
    d = np.full(len(df), None, dtype=object)
    p = np.full(len(df), np.nan)
    for tr, te in stratified_folds(df):
        train = df.iloc[tr] if train_on_synthetic else df.iloc[tr].query("source == 'hf'")
        system.fit(train)
        d[te] = system.decide(df.text.iloc[te])
        if hasattr(system, "p_urgent"):
            p[te] = system.p_urgent(df.text.iloc[te])
    return d, p
