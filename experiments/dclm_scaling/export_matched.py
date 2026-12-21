"""Write atomic per-run and paired results until this specific DCLM queue exits."""

import argparse
import csv
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def load(name, default=None):
    f = ROOT / name
    return json.loads(f.read_text()) if f.is_file() else default


def export(name, cols, items):
    tmp = ROOT / f".{name}.{os.getpid()}.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.writer(file, delimiter=";")
        w.writerow(cols.split())
        for row in items:
            w.writerow(
                [str(x).replace(".", ",") if isinstance(x, float) else x for x in row]
            )
    tmp.replace(ROOT / name)


def snapshot():
    previous = load("previous.json", [])
    current = load("scores.json", [])
    controls = [
        r
        for r in previous
        if r["arm"] == "canonical"
        and int(r["global_batch"]) == 48
        and float(r["lr"]) in (0.002, 0.0028)
    ]
    data = controls + current
    rows = []
    grouped = {}
    for r in data:
        k = (
            r["stage"],
            r["size"],
            int(r["seed"]),
            int(r["tokens"]),
            float(r["lr"]),
            int(r["global_batch"]),
        )
        a = r["arm"]
        assert len(r["losses"]) == 4 and a not in grouped.setdefault(k, {})
        grouped[k][a] = r
        rows.append(
            [
                *k,
                a,
                *r["losses"],
                r["seconds"],
                r["tokens_per_s"],
                max(r["peak_mib"]) / 1024,
                r["job"],
            ]
        )
    cols = "stage size seed tokens lr batch"
    export(
        "matched-results.csv",
        cols + " arm CE25 CE50 CE75 CE100 seconds tokens_per_s peak_GiB job",
        rows,
    )
    pairs = []
    for k, arms in grouped.items():
        base = arms.get("canonical")
        if not base:
            continue
        for a, r in arms.items():
            if a == "canonical":
                continue
            pairs.append(
                [
                    *k,
                    a,
                    base["losses"][-1],
                    r["losses"][-1],
                    base["losses"][-1] - r["losses"][-1],
                    r["seconds"] / base["seconds"],
                ]
            )
    export("matched-pairs.csv", cols + " arm CE_base CE_arm gain cost_ratio", pairs)
    print(
        time.strftime("%F %T"),
        len(current),
        "new",
        len(controls),
        "reused",
        len(pairs),
        "pairs",
        flush=True,
    )


def follow():
    pid = int((ROOT / "matched.pid").read_text())
    seen = None
    while True:
        status = load("status.json", {}).get("status")
        f = ROOT / "scores.json"
        stamp = f.stat().st_mtime_ns if f.exists() else 0
        if (
            status in ("partial", "complete", "paused", "error")
            or not Path(f"/proc/{pid}").exists()
        ):
            snapshot()
            break
        if stamp != seen:
            snapshot()
            seen = stamp
        time.sleep(30)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--follow", action="store_true")
    if ap.parse_args().follow:
        follow()
    else:
        snapshot()
