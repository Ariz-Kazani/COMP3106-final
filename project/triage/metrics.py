import numpy as np

COSTS = {"fn": 10.0, "fp": 1.0, "esc": 0.5}


def total_cost(fn, fp, n_esc, costs=COSTS):
    return costs["fn"] * fn + costs["fp"] * fp + costs["esc"] * n_esc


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
