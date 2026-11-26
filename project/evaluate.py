import numpy as np

import triage as T


def run():
    df = T.load_data()
    hf = (df.source == "hf").to_numpy()
    y = df.label[hf].to_numpy()

    for model in [T.AlwaysUrgent(), T.Knn3(), T.LogReg("logreg"), T.LogReg("logreg_balanced", "balanced")]:
        d, _ = T.cross_validate(df, model)
        d_hf = d[hf]
        fnr = np.mean(d_hf[y == "urgent"] == T.NON_URGENT)
        rec = np.mean(d_hf[y == "non_urgent"] == T.NON_URGENT)
        esc = np.mean(d_hf == T.ESCALATE)
        print(f"{model.name:20s}  unsafe_fnr={fnr:.3f}  non_urgent_recall={rec:.3f}  esc={esc:.3f}")


if __name__ == "__main__":
    run()
