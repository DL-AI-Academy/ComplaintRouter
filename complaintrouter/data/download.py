"""Download the CFPB Consumer Complaint Database (CC0).

    python -m complaintrouter.data.download --out data/raw

The zip is several GB. Run it once, in the team folder, from a JupyterLab terminal.
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

CFPB_URL = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"{dest} already exists, skipping download")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "complaintrouter-data/0.1"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    shutil.move(tmp, dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=CFPB_URL)
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    args = ap.parse_args()
    path = download(args.url, args.out / Path(args.url).name)
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
