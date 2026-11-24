import argparse
import triage as T


def top_terms(model, text, k=5):
    vec, clf = model.pipe[0], model.pipe[-1]
    x = vec.transform([text]).tocoo()
    sign = 1 if clf.classes_[1] == "urgent" else -1
    contrib = sorted(zip(sign * clf.coef_[0][x.col] * x.data, vec.get_feature_names_out()[x.col]))
    return [w for c, w in contrib[::-1][:k] if c > 0], [w for c, w in contrib[:k] if c < 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="screen one call and exit")
    ap.add_argument("--top-k", type=int, default=5, help="terms to show per direction")
    args = ap.parse_args()

    df = T.load_data()
    model = T.LogReg("logreg_reject", "balanced", reject=True).fit(df)

    def screen(text):
        p = model.p_urgent([text])[0]
        print(f"\n>>> {model.decide([text])[0]}   p(urgent) = {p:.2f}")
        up, down = top_terms(model, text, k=args.top_k)
        print("  towards urgent:    ", ", ".join(up) or "-")
        print("  towards non-urgent:", ", ".join(down) or "-")

    if args.text:
        return screen(args.text)
    try:
        while text := input("\ncall> ").strip():
            screen(text)
    except (EOFError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
