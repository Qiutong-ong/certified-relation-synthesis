"""Fetch pinned PMLB and UCI inputs to a user-supplied data directory."""

import sys, hashlib, io, subprocess, json
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

UCI = {
    "275": "bike+sharing+dataset",
    "374": "appliances+energy+prediction",
    "243": "yacht+hydrodynamics",
    "551": "gas+turbine+co+and+nox+emission+data+set",
    "186": "wine+quality",
    "294": "combined+cycle+power+plant",
    "165": "concrete+compressive+strength",
    "242": "energy+efficiency",
    "291": "airfoil+self+noise",
}


def fetch(item):
    name, sha = item
    uci = name.endswith(".zip")
    code = name.split(".")[0]
    url = (
        f"https://archive.ics.uci.edu/static/public/{code}/{UCI[code]}.zip"
        if uci
        else f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{name}/{name}.tsv.gz"
    )
    data = subprocess.check_output(["curl", "--retry", "3", "-fsSL", url])
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Hash mismatch: " + name)
    if uci:
        (root / "uci" / name).write_bytes(data)
    else:
        df = pd.read_csv(io.BytesIO(data), compression="gzip", sep="\t")
        idx = np.random.default_rng(2103).permutation(len(df))[:1216]
        y = df.pop("target")
        np.savez(
            root / "samples" / (name + ".npz"),
            x=df.values[idx],
            y=y.values[idx],
            idx=idx,
            sha256=sha,
        )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for sub in ["samples", "uci"]:
        (root / sub).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                fetch,
                json.loads(Path(__file__).with_name("inputs.json").read_text()).items(),
            )
        )
