"""Load pinned multichannel panels without using future values for imputation."""

import hashlib
import subprocess
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path("../real11")
BASE = (
    "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/"
)
FILES = {
    "pems04": (
        "pems04.npz",
        "https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/main/data/PEMS04/PEMS04.npz",
        "95a3c9b720fffdb85f0330d09bfab41b0b3cad0ca86c0d7d5f3accacb4ac999a",
    ),
    "pems08": (
        "pems08.npz",
        "https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/main/data/PEMS08/PEMS08.npz",
        "e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075",
    ),
    "traffic": (
        "traffic.txt.gz",
        BASE + "traffic/traffic.txt.gz",
        "c7be5a00519d344a5ec0eabdbfec5ea0c7dd1eed5f9b1a3843a93bb88086a56d",
    ),
    "electricity": (
        "electricity.txt.gz",
        BASE + "electricity/electricity.txt.gz",
        "3c4c069588198c1fcc95cace7bb69c99922129edfd673b7286661dad20badefa",
    ),
    "beijing": (
        "beijing.zip",
        "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip",
        "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4",
    ),
    "solar": (
        "solar_AL.txt.gz",
        BASE + "solar-energy/solar_AL.txt.gz",
        "1ae9329c3e1032acbb8dd080bfc397c44507006812a715d2788f172820489a1c",
    ),
}


def load(name):
    filename, url, sha = FILES[name]
    file = ROOT / filename
    if not file.exists():
        ROOT.mkdir(exist_ok=True)
        data = subprocess.check_output(["curl", "--retry", "3", "-fsSL", url])
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("unexpected archive")
        file.write_bytes(data)
    if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
        raise ValueError("data mismatch")
    if name in ("pems04", "pems08"):
        with np.load(file, allow_pickle=False) as pack:
            rows = pack["data"]
            x = rows.reshape(len(rows), -1).astype("f")
        return x, np.ones_like(x, dtype=bool), 288
    if name != "beijing":
        x = pd.read_csv(file, header=None, dtype="f").to_numpy()
        return x, np.ones_like(x, dtype=bool), 144 if name == "solar" else 24
    with (
        ZipFile(file) as outer,
        ZipFile(BytesIO(outer.read("PRSA2017_Data_20130301-20170228.zip"))) as z,
    ):
        tables = []
        for path in sorted(z.namelist()):
            if not path.endswith(".csv"):
                continue
            df = pd.read_csv(BytesIO(z.read(path)))
            when = pd.to_datetime(df[["year", "month", "day", "hour"]])
            if not np.array_equal(
                when, pd.date_range("2013-03-01", periods=35064, freq="h")
            ):
                raise ValueError("unaligned station")
            tables.append(
                df.drop(columns=["No", "year", "month", "day", "hour", "wd", "station"])
            )
    df = pd.concat(tables, axis=1)
    return df.ffill().fillna(0).to_numpy("f"), df.notna().to_numpy(), 24


def panel(name):
    raw, mask, p = load(name)
    a, b, c = [int(len(raw) * f) for f in [0.6, 0.7, 0.8]]
    avg = raw[:a].mean(0, dtype=float)
    sd = raw[:a].std(0, dtype=float)
    if not (sd > 0).all():
        raise ValueError("constant channel")
    x = np.ascontiguousarray((raw - avg.astype("f")) / sd.astype("f"))
    origins = [np.arange(i, j - 95, 24) for i, j in [(a, b), (b, c), (c, len(x))]]
    return x, mask, p, a, origins


if __name__ == "__main__":
    for name in FILES:
        x, m, p, a, origins = panel(name)
        print(name, x.shape, m.mean(), list(map(len, origins)))
