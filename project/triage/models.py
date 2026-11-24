import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline

from triage.data import STOP_WORDS, make_vectorizer

URGENT, NON_URGENT, ESCALATE = "URGENT", "NON_URGENT", "ESCALATE"


class AlwaysUrgent:
    name = "always_urgent"

    def fit(self, df):
        return self

    def decide(self, texts):
        return np.full(len(texts), URGENT, dtype=object)


class LogReg:
    MAX_ITER = 5000

    def __init__(self, name="logreg", class_weight=None, reject=False, t_low=0.35, t_high=0.65):
        self.name = name
        self.class_weight = class_weight
        self.reject = reject
        self.t_low = t_low if reject else 0.5
        self.t_high = t_high if reject else 0.5

    def fit(self, df):
        vec = make_vectorizer(sublinear_tf=True, stop_words=STOP_WORDS)
        clf = LogisticRegression(class_weight=self.class_weight, max_iter=self.MAX_ITER)
        self.pipe = make_pipeline(vec, clf).fit(list(df.text), list(df.label))
        return self

    def p_urgent(self, texts):
        idx = list(self.pipe.classes_).index("urgent")
        return self.pipe.predict_proba(list(texts))[:, idx]

    def decide(self, texts):
        p = self.p_urgent(texts)
        return np.select([p < self.t_low, p >= self.t_high], [NON_URGENT, URGENT], ESCALATE).astype(object)


class Knn3:
    name = "knn3_similarity"
    K = 3

    def __init__(self, threshold=0.20, stop_words=None, sublinear_tf=False):
        self.threshold = threshold
        self.stop_words = stop_words
        self.sublinear_tf = sublinear_tf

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
        d = np.where(votes == Knn3.K, URGENT, NON_URGENT).astype(object)
        d[sims.mean(1) < t] = ESCALATE
        return d

    def fit(self, df):
        self.index = self.build_index(df.text, df.label)
        return self

    def decide(self, texts):
        sims, _, votes = self.neighbours(texts)
        return self._decide(sims, votes, self.threshold)
