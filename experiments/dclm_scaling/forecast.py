"""Freeze a baseline size forecast before measuring 1B. No trainer dependencies."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SIZES = (143846112, 277882322, 502068512, 1071151072)
HORIZONS = ((125829120, 2060), (501350400, 2061))


def anchors(path):
    with path.open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f, delimiter=";"))
    values = []
    for tokens, seed in HORIZONS:
        row = []
        for size in ("150M", "275M", "500M"):
            (ce,) = [
                float(r["CE100"].replace(",", "."))
                for r in data
                if r["arm"] == "canonical"
                and r["size"] == size
                and int(r["batch"]) == 48
                and float(r["lr"].replace(",", ".")) == 0.002
                and int(r["tokens"]) == tokens
                and int(r["seed"]) == seed
            ]
            if not math.isfinite(ce):
                raise ValueError("Invalid anchor")
            row.append(ce)
        values.append(row)
    return values


def fit(y, alpha):
    x = [(n / SIZES[0]) ** (-alpha) for n in SIZES]
    xbar, ybar = mean(x[:3]), mean(y)
    a = sum((u - xbar) * (v - ybar) for u, v in zip(x[:3], y, strict=True)) / sum(
        (u - xbar) ** 2 for u in x[:3]
    )
    c = ybar - a * xbar
    sse = sum((c + a * u - v) ** 2 for u, v in zip(x[:3], y, strict=True))
    return dict(a=a, c=c, sse=sse, ce_1b=c + a * x[3])


def forecast():
    values = anchors(ROOT / "measurements" / "DCLM-94.csv")
    alpha = min(
        (i / 1000 for i in range(50, 1501)),
        key=lambda t: sum(fit(y, t)["sse"] for y in values),
    )
    return dict(
        sizes=SIZES,
        lr=0.002,
        batch=48,
        shared_alpha=alpha,
        max_abs_error_ce=0.02,
        predictions=[
            dict(
                tokens=t,
                seed=s,
                training_ce=y,
                **fit(y, alpha),
                sensitivity={str(b): fit(y, b)["ce_1b"] for b in (0.1, 0.35, 0.6)},
            )
            for (t, s), y in zip(HORIZONS, values, strict=True)
        ],
    )


if __name__ == "__main__":
    print(json.dumps(forecast(), indent=2, allow_nan=False))
