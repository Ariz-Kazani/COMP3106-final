import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline

from triage.cv import stratified_folds
from triage.data import STOP_WORDS, make_vectorizer
from triage.metrics import COSTS, best_thresholds

URGENT, NON_URGENT, ESCALATE = "URGENT", "NON_URGENT", "ESCALATE"


class AlwaysUrgent:
    name = "always_urgent"

    def fit(self, df):
        return self

    def decide(self, texts):
        return np.full(len(texts), URGENT, dtype=object)


class LogReg:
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
    name = "knn3_similarity"
    K = 3
    THRESHOLD_GRID = np.round(np.arange(0, 0.61, 0.02), 2)
    MAX_ESC = 0.3

    def __init__(self, stop_words=None, sublinear_tf=False):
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
