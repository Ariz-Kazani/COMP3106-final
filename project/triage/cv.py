import numpy as np
from sklearn.model_selection import StratifiedKFold

from triage.data import SEED


def stratified_folds(df, k=5, seed=SEED):
    return StratifiedKFold(k, shuffle=True, random_state=seed).split(df, df["label"] + "|" + df["source"])


def cross_validate(df, system, train_on_synthetic=True):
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
