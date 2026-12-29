"""Reproduce the Pt100 instrument scenarios and matched NIST Pontius comparison."""
from fractions import Fraction as Q
from itertools import combinations
import json

import numpy as np
from scipy.stats import t as student_t

from field60 import weights
from fielddata import pt, runs
from fieldtest import load
from field60 import design


def cold(t):
    return np.where(t < 0, -4.183e-10 * t**3 * (t - 100), 0)


def polynomial(t):
    return np.stack((np.ones_like(t), t / 160, (t / 160) ** 2), axis=-1)


def cvd(t):
    return 100 * (1 + 3.9083e-3 * t - 5.775e-7 * t**2) + cold(t)


def invert(response, observed, domain):
    left = np.full(observed.shape, domain[0], dtype=float)
    right = np.full(observed.shape, domain[1], dtype=float)
    valid = (response(left) <= observed) & (observed <= response(right))
    for _ in range(40):
        mid = (left + right) / 2
        low = response(mid) < observed
        left = np.where(low, mid, left)
        right = np.where(low, right, mid)
    return np.where(valid, (left + right) / 2, np.nan)


def metrics(pred, truth, scale=1):
    error = (pred - truth) * scale
    finite = np.isfinite(error)
    return {"n": int(finite.sum()), "failed": int((~finite).sum()),
            "mae": float(np.nanmean(abs(error))),
            "rmse": float(np.sqrt(np.nanmean(error**2)))}


def platinum(seed=60751):
    rng = np.random.default_rng(seed)
    calibration = np.array(sorted({float(x) for x, _ in pt}))
    three = np.array([0, 4, 6])
    query = np.linspace(-40, 155, 97)
    # Use fixed designs and identical held-out observations for every method.
    # Each simulated device is calibrated separately. Its properties persist between
    # calibration and use; reference and read noise are sampled independently.
    trials = 1024
    result = {}
    classes = {"AA": (.1, .0017), "A": (.15, .002), "B": (.3, .005)}
    chains = {"four_wire": (.002, 1.0), "lead_and_self_heating_shift": (.02, 1.5)}
    for grade, (offset, slope) in classes.items():
        for chain, (lead_shift, heat_ratio) in chains.items():
            shape = (trials, 1)
            bias = rng.uniform(-1, 1, shape)
            tilt = rng.uniform(-1, 1, shape) * (1 - abs(bias))
            lead = rng.uniform(-.002, .002, shape)
            drift = rng.uniform(-lead_shift, lead_shift, shape)
            dissipation = rng.uniform(2, 8, shape)  # mW/°C, scenario values
            heat = rng.uniform(.5, 1, shape)  # excitation current in mA
            def observe(temp, usage):
                use_temp = temp + (heat / 1000) ** 2 * cvd(temp) * 1000 / (
                    dissipation / (heat_ratio if usage else 1))
                deviation = (offset + slope * abs(use_temp)) * (bias + tilt * use_temp / 160)
                analog = cvd(use_temp + deviation) + lead + (drift if usage else 0)
                noisy = analog + rng.uniform(-.003, .003, analog.shape)
                return np.round(noisy / .01) * .01
            indicated = calibration + rng.uniform(-.01, .01, (trials, len(calibration)))
            measured = observe(indicated, False)
            observed = observe(query, True)
            outcomes = {"IEC_nominal_CVD": metrics(invert(cvd, observed, (-50, 160)), query, 1000)}
            for method, selected, physical in (
                ("CRS_3", three, True), ("forward_quadratic_3", three, False),
                ("CVD_corrected_5", [0, 1, 2, 4, 6], True),
                ("CVD_corrected_7", np.arange(7), True),
            ):
                x, y = calibration[selected], measured[:, selected]
                beta = (y - (cold(x) if physical else 0)) @ np.linalg.pinv(polynomial(x)).T
                for edge in (-50, 160):
                    if np.any(beta[:, 1] + 2 * beta[:, 2] * edge / 160 <= 0):
                        raise ValueError("nonmonotone calibrated response")
                def evaluate(t):
                    return np.einsum("nqd,nd->nq", polynomial(t), beta) + (cold(t) if physical else 0)
                outcomes[method] = metrics(invert(evaluate, observed, (-50, 160)), query, 1000)
            result[f"{grade}/{chain}"] = outcomes
    return result


def sharp_three_point_box():
    """Enumerate the published grid with independent bounded readout error."""
    grid = tuple(sorted({x for x,_ in pt}))
    # 0.005 ohm from rounding, 0.003 ohm bounded read noise, 0.002 ohm
    # lead allowance, and 0.004 ohm for a 0.01°C reference error when
    # dR/dT <= 0.4 ohm/°C. A separate discrepancy/drift allowance is needed.
    e = Q("0.014")
    result = min((max(sum(abs(w)*e for w in weights(plan, x)) for x in grid), plan)
                 for plan in combinations(grid, 3))
    return {"grid_size": len(grid), "points": [str(x) for x in result[1]],
            "radius_ohm": str(result[0]), "radius_ohm_decimal": float(result[0])}


def pontius():
    x = np.arange(1, 21)
    design_matrix = polynomial((x - 10.5) * 16)
    # Distinct positions, equal weights, six readings and the same 20-point grid.
    plans = np.array(list(combinations(range(20), 6)))
    d = design_matrix[plans]
    gram = np.einsum("nki,nkj->nij", d, d)
    det = np.linalg.det(gram)
    best = np.flatnonzero(np.isclose(det, det.max(), rtol=1e-12, atol=0))
    d_opt = tuple(int(z) for z in plans[best[0]] + 1)
    selected = design(tuple(int(z) for z in x), 6, 1)[1]
    records = {}
    for key, positions in (("uniform", (1,5,9,12,16,20)), ("D_optimal", d_opt), ("CRS_design", selected)):
        ids = np.array(positions)-1
        a = design_matrix[ids]
        first, second = np.array(runs, dtype=float)
        y = first[ids]
        beta = np.linalg.lstsq(a, y, rcond=None)[0]
        residual = y-a@beta
        sigma = np.sqrt((residual@residual)/(len(y)-3))
        gram_inv = np.linalg.inv(a.T@a)
        def response(load):
            return polynomial((load-10.5)*16) @ beta
        def halfwidth(load):
            z = polynomial((load-10.5)*16)
            leverage = np.einsum("...i,ij,...j->...", z, gram_inv, z)
            return student_t.ppf(.975,len(y)-3)*sigma*np.sqrt(1+leverage)
        mesh = np.linspace(0,21,421)
        for f in (response(mesh), response(mesh)+halfwidth(mesh), response(mesh)-halfwidth(mesh)):
            if not np.all(np.diff(f)>0):
                raise ValueError("nonmonotone NIST inversion grid")
        center = response(x)
        width = halfwidth(x)
        preds = invert(response, second, (0, 21))
        lower = invert(lambda z: response(z)+halfwidth(z), second, (0,21))
        upper = invert(lambda z: response(z)-halfwidth(z), second, (0,21))
        records[key] = {"positions": positions,
                        "NIST_inverse": {**metrics(preds,x,150000),
                            "covered": int(((lower<=x)&(x<=upper)).sum()),
                            "max_width_load": float(np.nanmax(upper-lower)*150000)},
                        "NIST_response": {"covered": int((abs(second-center)<=width).sum()),
                            "max_width": float(max(2*width))},
                        "CRS_response": load(positions,Q(".0005"))}
    return records


if __name__ == "__main__":
    print(json.dumps({"pt100": platinum(), "bounded_design": sharp_three_point_box(),
                      "pontius": pontius()}, indent=2, allow_nan=False))
