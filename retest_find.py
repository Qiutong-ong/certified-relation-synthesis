"""Retest Find with a fresh Pt100 simulation and exact curvature comparisons."""
import json
from fractions import Fraction
from itertools import combinations

from check60 import check
from curvature60 import plans
from fieldtest import platinum as bipm_replay
from validation_find import platinum, pontius


def curvature_amplification(positions):
    def four_point_amplification(core):
        left, inner_left, inner_right, right = core
        best_product = max(
            (middle - left) * (right - middle)
            for middle in (inner_left, inner_right)
        )
        return Fraction(81, best_product)
    return max(four_point_amplification(core) for core in combinations(positions, 4))


def main():
    pontius_results = pontius()
    certificate = check()
    optimum, ties = plans(range(1, 21))
    choices = {
        "curvature_optimal": list(ties[0]),
        "uniform": pontius_results["uniform"]["positions"],
        "D_optimal": pontius_results["D_optimal"]["positions"],
    }
    results = {name: {"positions": positions,
                      "factor": str(curvature_amplification(positions))}
               for name, positions in choices.items()}
    assert Fraction(results["curvature_optimal"]["factor"]) == optimum
    replay = bipm_replay()
    output = {"pt100_simulation_seed": 78261, "pt100_simulation": platinum(78261),
              "bipm_table": {"plan": replay["plan"], "heldout": replay["primary"]},
              "pontius": pontius_results, "curvature_designs": results,
              "curvature_certificate": certificate}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
