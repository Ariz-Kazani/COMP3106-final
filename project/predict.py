import argparse
import triage as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="screen one call and exit")
    args = ap.parse_args()

    df = T.load_data()
    model = T.LogReg("logreg_reject", "balanced", reject=True).fit(df)

    def screen(text):
        p = model.p_urgent([text])[0]
        print(f"\n>>> {model.decide([text])[0]}   p(urgent) = {p:.2f}")

    if args.text:
        return screen(args.text)
    try:
        while text := input("\ncall> ").strip():
            screen(text)
    except (EOFError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
