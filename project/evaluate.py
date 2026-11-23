import numpy as np
from sklearn.model_selection import train_test_split

import triage as T


def run():
    df = T.load_data()
    strata = df["label"] + "|" + df["source"]
    train, rest = train_test_split(df, test_size=0.30, stratify=strata, random_state=T.SEED)
    _, test = train_test_split(rest, test_size=0.50, stratify=rest["label"] + "|" + rest["source"], random_state=T.SEED)
    hf_test = test[test.source == "hf"]

    for model in [T.AlwaysUrgent(), T.Knn3(), T.LogReg("logreg"), T.LogReg("logreg_balanced", "balanced")]:
        model.fit(train)
        d = model.decide(hf_test.text)
        y = hf_test.label.to_numpy()
        fnr = np.mean(d[y == "urgent"] == T.NON_URGENT)
        rec = np.mean(d[y == "non_urgent"] == T.NON_URGENT)
        esc = np.mean(d == T.ESCALATE)
        print(f"{model.name:20s}  unsafe_fnr={fnr:.3f}  non_urgent_recall={rec:.3f}  esc={esc:.3f}")


if __name__ == "__main__":
    run()
