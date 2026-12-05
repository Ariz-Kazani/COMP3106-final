"""Demo: describe a call, get URGENT / NON_URGENT / ESCALATE and the reasons behind it.

    python predict.py                                     # interactive
    python predict.py "my dad collapsed and isn't breathing"
    python predict.py --cost-esc 0.2                      # cheaper review turns the escalation band on
"""

import argparse
import re

import triage as T

PHONE_RE = re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b")
SNIPPET_LEN = 100


def top_terms(model, text, k=5):
    """Words in the text that pushed p(urgent) up or down the most."""
    vec, clf = model.pipe[0], model.pipe[-1]
    x = vec.transform([text]).tocoo()
    sign = 1 if clf.classes_[1] == "urgent" else -1
    contrib = sorted(zip(sign * clf.coef_[0][x.col] * x.data, vec.get_feature_names_out()[x.col]))
    return [w for c, w in contrib[::-1][:k] if c > 0], [w for c, w in contrib[:k] if c < 0]


def build_model(df, cost_esc):
    """The deployed system: cost-sensitive logreg with a reject band."""
    costs = {**T.COSTS, "esc": cost_esc}
    return T.LogReg("logreg_cost_reject", "balanced", reject=True, costs=costs).fit(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="screen one call and exit")
    ap.add_argument("--cost-esc", type=float, default=T.COSTS["esc"])
    ap.add_argument("--top-k", type=int, default=5, help="terms to show per direction")
    args = ap.parse_args()

    df = T.load_data()
    model = build_model(df, args.cost_esc)
    # Neighbours are for explanation only; stop words removed so "I", "the", "um" don't drive them.
    lookup = T.Knn3(stop_words=T.STOP_WORDS, sublinear_tf=True)
    lookup.index = lookup.build_index(df.text, df.label)
    print(f"Trained on {len(df)} calls. NON_URGENT if p(urgent) < {model.t_low:.2f}, "
          f"URGENT if >= {model.t_high:.2f}, otherwise ESCALATE.")

    def screen(text):
        p = model.p_urgent([text])[0]
        print(f"\n>>> {model.decide([text])[0]}   p(urgent) = {p:.2f}")
        up, down = top_terms(model, text, k=args.top_k)
        print("  towards urgent:    ", ", ".join(up) or "-")
        print("  towards non-urgent:", ", ".join(down) or "-")
        sims, idx, _ = lookup.neighbours([text])
        for s, i in zip(sims[0], idx[0]):
            row = df.iloc[i]
            snippet = PHONE_RE.sub("[PHONE]", row.text)[:SNIPPET_LEN]
            print(f"  {s:.2f} similar to {row.id} ({row.label}): {snippet}...")

    if args.text:
        return screen(args.text)
    try:
        while text := input("\ncall> ").strip():
            screen(text)
    except (EOFError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
