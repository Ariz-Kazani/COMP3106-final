import numpy as np
import pandas as pd

import triage as T


def test_escalation_is_never_a_success():
    m = T.summarize(["urgent", "urgent", "non_urgent", "non_urgent"],
                    [T.ESCALATE, T.URGENT, T.URGENT, T.ESCALATE])
    assert m["urgent_detection"] == 0.5 and m["unsafe_fnr"] == 0 and m["non_urgent_recall"] == 0
    assert m["escalation_rate"] == 0.5 and m["cost_per_call"] == (1 + 2 * 0.5) / 4


def test_wilson_interval_brackets_the_estimate():
    lo, hi = T.wilson(3, 30)
    assert 0 < lo < 0.1 < hi < 0.3


def test_wilson_is_nan_for_empty_sample():
    lo, hi = T.wilson(0, 0)
    assert np.isnan(lo) and np.isnan(hi)


def test_thresholds_escalate_only_the_overlap_when_review_is_cheap():
    p, y = [0.4, 0.45, 0.5, 0.55], ["non_urgent", "urgent", "non_urgent", "urgent"]
    t_low, t_high = T.best_thresholds(p, y, {"fn": 10, "fp": 1, "esc": 0.1})
    assert t_low == 0.41 and t_high == 0.51  # NON_URGENT, ESCALATE, ESCALATE, URGENT


def test_thresholds_never_dismiss_an_emergency_when_misses_are_expensive():
    p, y = [0.1, 0.2, 0.3, 0.8], ["non_urgent", "urgent", "non_urgent", "urgent"]
    t_low, _ = T.best_thresholds(p, y, {"fn": 100, "fp": 1, "esc": 0.4})
    assert t_low <= 0.2


def test_negations_are_kept():
    assert {"not", "no", "never"}.isdisjoint(T.STOP_WORDS)


class Spy(T.AlwaysUrgent):
    seen = []

    def fit(self, df):
        self.seen.append(set(df.id))
        return self


def test_cv_predicts_each_row_once_without_leakage_and_can_drop_synthetic_rows():
    df = pd.DataFrame({"id": [f"r{i}" for i in range(40)], "text": ["x"] * 40,
                       "label": ["urgent", "non_urgent"] * 20, "source": ["hf"] * 30 + ["synthetic"] * 10})
    d, _ = T.cross_validate(df, Spy())
    assert (d == T.URGENT).all()
    assert all(len(s) == 32 for s in Spy.seen)  # 4/5 of the rows, test fold held out
    Spy.seen.clear()
    T.cross_validate(df, Spy(), train_on_synthetic=False)
    assert all(not any(i in s for i in df.id[30:]) for s in Spy.seen)


def test_total_cost_weights_each_error_type():
    assert T.total_cost(1, 2, 4, {"fn": 10, "fp": 1, "esc": 0.5}) == 14


def test_knn_majority_vote_is_two_of_three():
    d = T.Knn3._decide(np.ones((3, 3)), np.array([1, 2, 3]), 0.0)
    assert list(d) == [T.NON_URGENT, T.URGENT, T.URGENT]


def test_logreg_decide_uses_both_thresholds():
    m = T.LogReg("x")
    m.t_low, m.t_high = 0.3, 0.7
    m.p_urgent = lambda texts: np.array([0.1, 0.5, 0.9])
    assert list(m.decide(["a", "b", "c"])) == [T.NON_URGENT, T.ESCALATE, T.URGENT]


def test_folds_cover_every_row_once():
    df = pd.DataFrame({"label": ["urgent", "non_urgent"] * 10, "source": ["hf"] * 20})
    seen = sorted(int(i) for _, te in T.stratified_folds(df) for i in te)
    assert seen == list(range(20))
