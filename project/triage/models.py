import numpy as np
from sklearn.linear_model import LogisticRegression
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

    def __init__(self, name="logreg", class_weight=None):
        self.name = name
        self.class_weight = class_weight

    def fit(self, df):
        vec = make_vectorizer(sublinear_tf=True, stop_words=STOP_WORDS)
        clf = LogisticRegression(class_weight=self.class_weight, max_iter=self.MAX_ITER)
        self.pipe = make_pipeline(vec, clf).fit(list(df.text), list(df.label))
        return self

    def p_urgent(self, texts):
        idx = list(self.pipe.classes_).index("urgent")
        return self.pipe.predict_proba(list(texts))[:, idx]

    def decide(self, texts):
        return np.where(self.p_urgent(texts) >= 0.5, URGENT, NON_URGENT).astype(object)
