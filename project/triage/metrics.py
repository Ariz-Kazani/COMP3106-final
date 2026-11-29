import math
import numpy as np

Z_95 = 1.96
COSTS = {"fn": 10.0, "fp": 1.0, "esc": 0.5}


def wilson(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    z2 = z * z
    p, denom = k / n, 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def total_cost(fn, fp, n_esc, costs=COSTS):
    return costs["fn"] * fn + costs["fp"] * fp + costs["esc"] * n_esc


def summarize(y, d, costs=COSTS):
    y, d = np.asarray(y), np.asarray(d)
    urg, non, esc = y == "urgent", y == "non_urgent", d == "ESCALATE"
    fn, fp = np.sum(urg & (d == "NON_URGENT")), np.sum(non & (d == "URGENT"))
    counts = {"unsafe_fnr": (fn, urg.sum()),
              "urgent_detection": (np.sum(urg & (d == "URGENT")), urg.sum()),
              "non_urgent_recall": (np.sum(non & (d == "NON_URGENT")), non.sum()),
              "escalation_rate": (esc.sum(), len(y))}
    out = {"n": len(y), "esc_non_urgent": int(np.sum(non & esc)), "esc_urgent": int(np.sum(urg & esc))}
    for name, (k, n) in counts.items():
        out[name] = k / n if n else math.nan
        out[name + "_lo"], out[name + "_hi"] = wilson(int(k), int(n))
    out["cost_per_call"] = total_cost(fn, fp, esc.sum(), costs) / len(y)
    return out


def best_thresholds(p, y, costs=COSTS, grid=np.round(np.linspace(0, 1, 101), 2)):
    p, urg = np.asarray(p)[:, None], (np.asarray(y) == "urgent")[:, None]
    below = p < grid
    fn = (below & urg).sum(0)
    fp = (~below & ~urg).sum(0)
    n_below = below.sum(0)
    i, j = np.indices((len(grid), len(grid)))
    n_esc = n_below[j] - n_below[i]
    cost = np.where(j >= i, total_cost(fn[i], fp[j], n_esc, costs), np.inf)
    best = np.lexsort((j.ravel(), n_esc.ravel(), np.round(cost.ravel(), 9)))[0]
    return float(grid[i.ravel()[best]]), float(grid[j.ravel()[best]])
