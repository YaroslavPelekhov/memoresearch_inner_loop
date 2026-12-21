"""Reproduce the 48-run DCLM pilot audit and create an offline report.

Run with a snapshot directory containing exact.json, clip.json and pilot.tsv.
This program never queues new jobs. All loss differences are in nats/token.
"""

import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

SIZES = ("150M", "500M")
ARMS = ("canonical", "idea_0005", "idea_0014")
N = (143846112, 502068512)
TOKENS = 125829120


def export(path, columns, rows, sep=";"):
    with path.open(
        "w", encoding="utf-8-sig" if sep == ";" else "utf-8", newline=""
    ) as f:
        writer = csv.writer(f, delimiter=sep, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(
                [
                    str(x).replace(".", ",")
                    if sep == ";" and isinstance(x, float)
                    else x
                    for x in row
                ]
            )


def interpolate(n, exponent, losses):
    # At ONE D, E + B D^-beta is a single intercept. Exponent is assumed.
    x, y = N
    return losses[0] + (losses[1] - losses[0]) * math.expm1(
        -exponent * math.log(n / x)
    ) / math.expm1(-exponent * math.log(y / x))


def main(path):
    raw = json.loads((path / "exact.json").read_text())
    clips = json.loads((path / "clip.json").read_text())
    with (path / "pilot.tsv").open() as f:
        plan = list(csv.DictReader(f, delimiter="\t"))
    keys = ("size", "arm", "lr", "global_batch", "seed", "tokens", "steps")

    def key(r):
        return tuple(r[k] for k in keys)

    assert len(raw) == 48 and len(set(map(key, raw))) == len(raw)
    assert set(map(key, raw)) == {key(r) for r in plan if r["stage"] == "tune"}
    grid = {}
    for r in raw:
        s, a, lr, b = r["size"], r["arm"], float(r["lr"]), int(r["global_batch"])
        steps = int(r["steps"])
        assert steps * b * 2048 == int(r["tokens"]) == TOKENS and int(r["seed"]) == 2060
        assert r["eval_steps"] == [steps * i // 4 for i in range(1, 5)]
        assert len(r["losses"]) == 4 and all(math.isfinite(x) for x in r["losses"])
        assert r["seconds"] > 0 and len(r["ranks"]) == 2
        stats = clips[r["job"]]
        grid[s, a, lr, b] = dict(
            size=s,
            arm=a,
            lr=lr,
            b=b,
            loss=r["losses"],
            minutes=r["seconds"] / 60,
            speed=round(r["tokens_per_s"]),
            params=r["parameters"],
            allocated=max(t["allocated_mib"] for t in r["ranks"]) / 1024,
            peak=max(r["peak_mib"]) / 1024,
            steps=steps,
            clips=int(sum(stats["gradient_clipping/was_applied"])),
            checks=len(stats["gradient_clipping/was_applied"]),
            nonfinite=int(sum(stats["gradient_clipping/nonfinite"])),
            job=r["job"],
        )

    def loss(k):
        return grid[k]["loss"][-1]

    def pick(group, i):
        return min(group, key=lambda k: (grid[k]["loss"][i], k))

    by_arm = [[k for k in grid if k[:2] == (s, a)] for s in SIZES for a in ARMS]
    best = [grid[pick(g, -1)] for g in by_arm]
    matched = [
        [(s, a, lr, b) for a in ARMS] for s, arm, lr, b in grid if arm == "canonical"
    ]
    early = []
    for i in range(3):
        regrets = [loss(pick(g, i)) - loss(pick(g, -1)) for g in matched]
        early.append(
            dict(
                part=(i + 1) * 25,
                recipe=sum(pick(g, i) == pick(g, -1) for g in by_arm),
                top1=regrets.count(0),
                regret=mean(regrets),
                top2=sum(
                    pick(g, -1) in sorted(g, key=lambda k: (grid[k]["loss"][i], k))[:2]
                    for g in matched
                ),
            )
        )
    batches = [
        loss((s, a, lr, 160)) - loss((s, a, lr, 80)) for s, a, lr, b in grid if b == 80
    ]
    common = sorted(
        {(b, lr) for s, a, lr, b in grid if all((t, a, lr, b) in grid for t in SIZES)}
    )

    def gain(s, a, lr, b):
        return loss((s, ARMS[0], lr, b)) - loss((s, a, lr, b))

    transfer = [
        dict(arm=a, lr=lr, b=b, x=gain(SIZES[0], a, lr, b), y=gain(SIZES[1], a, lr, b))
        for b, lr in common
        for a in ARMS[1:]
    ]
    for (s, a, lr, b), r in grid.items():
        r["delta"] = gain(s, a, lr, b)
        r["ppl"] = math.exp(r["loss"][-1])
    horizons = (277882322, 1071151072, 3018230428)
    curves = []
    for recipe, values in [
        ("grid", [best[i]["loss"][-1] for i in (0, 3)]),
        ("fixed", [loss((s, ARMS[0], 0.001, 80)) for s in SIZES]),
    ]:
        for alpha in (0.1, 0.3, 0.5):
            assert all(
                abs(interpolate(n, alpha, values) - y) < 1e-10
                for n, y in zip(N, values)
            )
            curves.append(
                dict(
                    recipe=recipe,
                    alpha=alpha,
                    anchors=values,
                    estimates=[interpolate(n, alpha, values) for n in horizons],
                )
            )
    # Ordered proposal. Pilot runner uses microbatch 8 on two workers.
    jobs = []
    for a in ARMS:
        for s, ls in [("500M", (0.0014, 0.002)), ("150M", (0.0028, 0.004))]:
            for lr in ls:
                assert (s, a, lr, 80) not in grid
                jobs.append(["tune", s, a, 2060, lr, 80, 768, TOKENS, "extension"])
    export(path / "proposed-grid.tsv", list(plan[0]), jobs, "\t")

    def budget(proposed):
        return sum(
            median(
                r["minutes"]
                for r in grid.values()
                if (r["size"], r["arm"], r["b"]) == (j[1], j[2], j[5])
            )
            for j in proposed
        )

    report = dict(
        rows=list(grid.values()),
        best=best,
        early=early,
        transfer=transfer,
        curves=curves,
        batch_wins=sum(x > 0 for x in batches),
        batch_median=median(batches),
        matches=sum(r["x"] * r["y"] > 0 for r in transfer),
        mae=mean(abs(r["x"] - r["y"]) for r in transfer),
        zero=mean(abs(r["y"]) for r in transfer),
        gpu_hours=sum(r["seconds"] for r in raw) / 1800,
        minutes=[budget(jobs[:n]) for n in (4, 8, 12)],
    )
    cols = (
        ["Размер", "Модель", "Параметры", "Seed", "Токены", "Шаги", "LR", "Batch"]
        + ["CE " + str(i) + "%" for i in (25, 50, 75, 100)]
        + [
            "PPL",
            "CE базы минус CE модели",
            "Минуты",
            "Токенов/с",
            "Пик PyTorch, ГиБ/карту",
            "Пик GPU, ГиБ/карту",
            "Клиппинг",
            "Проверок",
            "Нечисловые градиенты в проверках",
            "ID",
        ]
    )
    export(
        path / "results-48.csv",
        cols,
        (
            [
                r["size"],
                r["arm"],
                r["params"],
                2060,
                TOKENS,
                r["steps"],
                r["lr"],
                r["b"],
                *r["loss"],
                r["ppl"],
                r["delta"],
                r["minutes"],
                r["speed"],
                r["allocated"],
                r["peak"],
                r["clips"],
                r["checks"],
                r["nonfinite"],
                r["job"],
            ]
            for r in grid.values()
        ),
    )
    data = json.dumps(report, ensure_ascii=False, allow_nan=False)
    (path / "analysis.json").write_text(data)
    print(
        {
            k: v
            for k, v in report.items()
            if k not in ("rows", "best", "transfer", "curves")
        }
    )
    template = Path(__file__).with_name("pilot_report.html")
    if template.exists():
        (path / "dashboard.html").write_text(
            template.read_text().replace("/*DATA*/null", data)
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
