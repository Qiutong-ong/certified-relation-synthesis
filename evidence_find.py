"""Replay the Pontius fault case and bracket fixed-threshold error budgets."""
import json
from fractions import Fraction

from curvature60 import classify, plans
from fielddata import runs
from replay60 import curvature

BASE_ERROR = Fraction("0.0005")
THRESHOLD = -BASE_ERROR / Fraction("0.49")
FAULT_LOAD = 20
FAULT_OFFSET = Fraction("0.018")


def bounds(data, error, drop):
    found = curvature(data, error, drop)
    if found is None:
        raise ArithmeticError("Expected a feasible branch")
    return found


def margin(data):
    # The original observations must have a joint feasible explanation.
    bounds(data, BASE_ERROR, 0)

    def passes(error):
        # Any explanation after replacement and one allowed deletion
        # contains >=4 unmodified readings among the original six.
        return bounds(data, error, 2)[1] < THRESHOLD

    # Since the original full system is feasible for all larger errors,
    # passing is monotone as the four-row tubes expand.
    low, high = BASE_ERROR, Fraction("0.002")
    assert passes(low) and not passes(high)
    while high - low > Fraction("0.000000000001"):
        middle = (low + high) / 2
        if passes(middle):
            low = middle
        else:
            high = middle
    assert passes(low) and not passes(high)
    return {"certified_lower": float(low), "excluded_upper": float(high),
            "exact_bracket": [str(low), str(high)]}


def experiment():
    _, optima = plans(range(1, 21))
    designs = {"D_optimal": (1, 2, 10, 11, 19, 20),
               "uniform": (1, 5, 9, 12, 16, 20),
               "CRS": optima[0]}
    outcome = {}
    for name, positions in designs.items():
        cases = []
        margins = []
        for run in runs:
            data = {n: run[n - 1] for n in positions}
            damaged = {**data, FAULT_LOAD: data[FAULT_LOAD] + FAULT_OFFSET}
            label, interval = classify(damaged, BASE_ERROR)
            assert interval == curvature(damaged, BASE_ERROR, 1)
            cases.append({"label": label, "bounds": list(map(float, interval)),
                          "exact_bounds": list(map(str, interval))})
            if name != "D_optimal":
                margins.append(margin(data))
        outcome[name] = {"positions": positions, "cases": cases}
        if margins:
            outcome[name]["margins"] = margins
    return {"response_budget": str(BASE_ERROR), "negative_threshold": str(THRESHOLD),
            "fault_load_index": FAULT_LOAD, "fault_offset": str(FAULT_OFFSET),
            "designs": outcome,
            "measurement_examples": [
                {"d": d, "k": k, "fixed": (2*k+1)*d, "adaptive": (k+1)*d+k}
                for d, k in ((3, 2), (3, 20), (9, 8), (100, 20))
            ]}


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, allow_nan=False))
