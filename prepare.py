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
    if len(entries) != 17:
        raise SystemExit(f"Expected 17 models in SHA256SUMS, got {len(entries)}")
    for line in entries:
        expected, rel = line.split("  ", 1)
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Invalid checksum for {rel}")
        print("OK", rel)

    # Verify original 32-seed paired report
    report = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
    seeds = (ROOT / "runs/a0-ironclad/loop-paired-115-32/seeds.txt").read_text().splitlines()
    if len(set(seeds)) != 32 or [g["seed"] for g in report["games"]] != seeds:
        raise SystemExit("Seed list and paired 32-seed report differ")
    for tag, row in report["summary"].items():
        wins = sum(g[tag]["outcome"] == "won" for g in report["games"])
        if wins != row["wins"] or len(seeds) != row["games"]:
            raise SystemExit("Invalid paired 32-seed count")
        print("32-seed", tag, wins, "/", row["games"])

    # Verify teacher-free CompactLoop 128-seed paired report
    report128 = json.loads((ROOT / "results/compact-loop-128.json").read_text(encoding="utf-8"))
    seeds128 = (ROOT / "runs/a0-ironclad/compact-loop-3585/seeds.txt").read_text().splitlines()
    if len(set(seeds128)) != 128 or [g["seed"] for g in report128["games"]] != seeds128:
        raise SystemExit("Seed list and paired 128-seed report differ")
    for tag, row in report128["summary"].items():
        wins = sum(g[tag]["outcome"] == "won" for g in report128["games"])
        fails = sum(bool(g[tag]["failed"]) for g in report128["games"])
        if wins != row["wins"] or fails != row["failed"] or len(seeds128) != row["games"]:
            raise SystemExit(f"Invalid paired 128-seed count for {tag}")
        print("128-seed", tag, wins, "/", row["games"], f"(failed={fails})")

    # Verify Spire Zero distilled A0 (127-seed) + A10 (128-seed) paired benchmark
    bench = json.loads((ROOT / "results/sz-distill-benchmark.json").read_text(encoding="utf-8"))
    for key, seed_path, expected_n in (
        ("a0_127", "runs/a0-ironclad/sz-distill-compact-loop/seeds-a0-127.txt", 127),
        ("a10_128", "runs/a0-ironclad/sz-distill-compact-loop/seeds-a10-128.txt", 128),
    ):
        part = bench[key]
        s_list = (ROOT / seed_path).read_text().splitlines()
        if len(set(s_list)) != expected_n or [g["seed"] for g in part["games"]] != s_list:
            raise SystemExit(f"Seed list mismatch for {key}")
        for tag, row in part["summary"].items():
            wins = sum(g[tag]["outcome"] == "won" for g in part["games"])
            fails = sum(bool(g[tag]["failed"]) for g in part["games"])
            if wins != row["wins"] or fails != row["failed"] or expected_n != row["games"]:
                raise SystemExit(f"Invalid count for {key}/{tag}")
            print(key, tag, wins, "/", row["games"], f"(failed={fails})")

    # Verify AlphaDefect CompactLoop R1[0:200] A10 NoSL paired benchmark
    ad_bench = json.loads((ROOT / "results/alphadefect-r1-200.json").read_text(encoding="utf-8"))
    ad_seeds = (ROOT / "alphadefect-compact-loop/seeds-r1-200.txt").read_text(encoding="ascii").splitlines()
    if len(set(ad_seeds)) != 200 or [g["seed"] for g in ad_bench["games"]] != ad_seeds:
        raise SystemExit("Seed list mismatch for alphadefect-r1-200")
    for tag, row in ad_bench["summary"].items():
        wins = sum(bool(g[tag]["win"]) for g in ad_bench["games"])
        stuck = sum(bool(g[tag]["stuck"]) for g in ad_bench["games"])
        if wins != row["wins"] or stuck != row["stuck"] or 200 != row["games"]:
            raise SystemExit(f"Invalid count for alphadefect-r1-200/{tag}")
        print("ad-r1-200", tag, wins, "/", row["games"], f"(stuck={stuck})")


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
