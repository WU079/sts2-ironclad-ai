"""Check published models, optionally set up the matching upstream source tree."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/shinnku-nikaidou/spire-zero.git"
COMMIT = "fdbfe56b538d7b9323aa55ea25ab401b61a857d4"


def verify():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    if len(entries) != 5:
        raise SystemExit("Expected five models in SHA256SUMS")
    for line in entries:
        expected, rel = line.split("  ", 1)
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Invalid checksum for {rel}")
        print("OK", rel)
    report = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
    seeds = (ROOT / "runs/a0-ironclad/loop-paired-115-32/seeds.txt").read_text().splitlines()
    if len(set(seeds)) != 32 or [g["seed"] for g in report["games"]] != seeds:
        raise SystemExit("Seed list and paired report differ")
    for tag, row in report["summary"].items():
        wins = sum(g[tag]["outcome"] == "won" for g in report["games"])
        if wins != row["wins"] or len(seeds) != row["games"]:
            raise SystemExit("Invalid paired count")
        print(tag, wins, "/", row["games"])


def prepare(source):
    target = ROOT / "spire-zero"
    if target.exists():
        raise SystemExit("Skipped setup: spire-zero already exists. Use a fresh directory to avoid overwriting edits.")
    subprocess.run(["git", "init", str(target)], check=True)
    git = ["git", "-C", str(target)]
    subprocess.run(git + ["fetch", "--no-tags", "--depth=1", source, COMMIT], check=True)
    subprocess.run(git + ["checkout", "--detach", COMMIT], check=True)
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != COMMIT:
        raise SystemExit("Unexpected upstream revision")
    for file in (ROOT / "overlay").rglob("*"):
        if not file.is_file():
            continue
        dest = target / file.relative_to(ROOT / "overlay")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, dest)
    print("Prepared", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", help="also fetch the pinned Spire Zero sources and apply overlay/")
    parser.add_argument("--source", default=UPSTREAM, help="optional upstream Git mirror")
    args = parser.parse_args()
    verify()
    if args.setup:
        prepare(args.source)
