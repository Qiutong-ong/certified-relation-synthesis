import hashlib
import subprocess
from pathlib import Path

from crs_v05.download import UCI

names = {
    2: "adult",
    222: "bank+marketing",
    350: "default+of+credit+card+clients",
    159: "magic+gamma+telescope",
}


def main():
    for line in Path(__file__).with_name("sha256.txt").read_text().splitlines():
        sha, label = line.split()
        k = int(label)
        root = Path("../riskdata" if k in names else "../uci05")
        root.mkdir(exist_ok=True)
        file = root / f"{k}.zip"
        if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == sha:
            continue
        name = names[k] if k in names else UCI[label]
        url = f"https://archive.ics.uci.edu/static/public/{k}/{name}.zip"
        data = subprocess.check_output(["curl", "--retry", "3", "-fsSL", url])
        if hashlib.sha256(data).hexdigest() != sha or file.exists():
            raise ValueError(f"Validate {file} manually before continuing")
        file.write_bytes(data)


if __name__ == "__main__":
    main()
