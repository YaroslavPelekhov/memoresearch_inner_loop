"""Rebuild the completed DCLM snapshot from pilot, transfer and matched-plan directories."""

import csv
import json
import math
from pathlib import Path
import re
import sys
import tarfile


def build(old, out, new):
    pilot = json.loads((old / "exact.json").read_text())
    audit = json.loads((out / "audit.json").read_text())
    prior = json.loads((out / "275M-prior.json").read_text())
    assert len(pilot) == 48 and len(audit["results"]) == 18 and not audit["failures"]
    trials = pilot + audit["results"]
    raw = {}
    with tarfile.open(out / "logs-72.tar.gz", "r|gz") as f:
        for entry in f:
            if "/runs/tune-" in entry.name and entry.name.endswith("/train.log"):
                raw[entry.name.split("/")[-2]] = (
                    f.extractfile(entry).read().decode(errors="replace")
                )
    assert len(raw) == 66

    def key(r):
        return (r["size"], r["arm"], float(r["lr"]), int(r["global_batch"]))

    lookup = {key(r): r for r in trials}
    assert len(lookup) == 66

    def ce(size, lr, b=80, arm="canonical"):
        return lookup[size, arm, lr, b]["losses"][-1]

    for i, r in enumerate(trials):
        log = raw.pop(r["job"])

        def read(pattern):
            return [float(v) for v in re.findall(pattern, log)]

        s, a, lr, b = key(r)
        n = int(r["steps"])
        assert int(r["seed"]) == 2060 and n * 2048 * b == int(r["tokens"]) == 125829120
        assert len(r["ranks"]) == 2 and log.count("Eval batch=128/128") == 4
        assert f"[batch={n}/{n}]" in log
        assert len(r["losses"]) == 4 and all(
            abs(x - y) < 0.00006
            for x, y in zip(
                read(r"Eval metrics/eval/LanguageCrossEntropy: (\S+)"),
                r["losses"],
                strict=True,
            )
        )
        checks = read(r"Train gradient_clipping/nonfinite: (\S+)")
        assert checks and not any(checks)
        assert all(math.isfinite(v) for v in read(r"Train loss/train/total: (\S+)"))
        v = r["losses"][-1]
        r.update(
            series=1 if i < 48 else 2,
            lr=lr,
            global_batch=b,
            steps=n,
            seed=2060,
            tokens=125829120,
            parameters=int(re.search(r"n_params=(\d+)", log)[1]),
            delta=ce(s, lr, b) - v,
            ppl=math.exp(v),
            gpu_gib=max(r["peak_mib"]) / 1024,
            allocated_gib=max(q["allocated_mib"] for q in r["ranks"]) / 1024,
            checks=len(checks),
            clips=int(sum(read(r"Train gradient_clipping/was_applied: (\S+)"))),
        )
    columns = [
        "series",
        "size",
        "arm",
        "parameters",
        "seed",
        "lr",
        "global_batch",
        "steps",
        "tokens",
        "ce_25",
        "ce_50",
        "ce_75",
        "ce_100",
        "ppl",
        "delta",
        "seconds",
        "tokens_per_s",
        "gpu_gib",
        "allocated_gib",
        "checks",
        "clips",
        "job",
    ]
    for file, rs in [("dclm-66.csv", trials), ("transfer-18.csv", audit["results"])]:
        with (out / file).open("w", encoding="utf-8-sig", newline="") as fp:
            w = csv.writer(fp, delimiter=";")
            w.writerow(columns)
            for r in rs:
                row = dict(r, **dict(zip(columns[9:13], r["losses"], strict=True)))
                w.writerow(
                    [
                        str(round(row[k], 9)).replace(".", ",")
                        if isinstance(row[k], float)
                        else row[k]
                        for k in columns
                    ]
                )
    ns = (143846112, 277882322, 502068512)
    compare = []
    for lr in [0.001, 0.0014, 0.002]:
        x, y, z = [ce(s, lr) for s in ("150M", "275M", "500M")]
        for alpha in [0, 0.1, 0.3, 0.5]:

            def scale(n):
                return (
                    math.expm1(-alpha * math.log(n / ns[0]))
                    if alpha
                    else math.log(n / ns[0])
                )

            estimate = x + (z - x) * scale(ns[1]) / scale(ns[2])
            if lr == 0.001 and alpha:
                frozen = next(
                    t["loss"] for t in prior["scenarios"] if t["alpha"] == alpha
                )
                assert abs(estimate - frozen) < 1e-9
            compare.append(
                dict(
                    lr=lr,
                    alpha=alpha,
                    y=y,
                    p=estimate,
                    error=abs(y - estimate),
                    pre=lr == 0.001 and bool(alpha),
                )
            )
    batch = [
        ce(s, lr, 80) - ce(s, lr, 48)
        for s, a, lr, b in lookup
        if a == "canonical" and b == 48
    ]
    with (new / "screen.tsv").open() as fp:
        plan = list(csv.DictReader(fp, delimiter="\t"))
    assert len(plan) == 18 and all(key(r) not in lookup for r in plan)
    t = {
        s: next(
            r["seconds"] for r in trials if r["size"] == s and r["global_batch"] == 48
        )
        for s in ("150M", "275M", "500M")
    }
    short = sum(t[r["size"]] for r in plan) / 3600
    long = sum(t.values()) * 4 * 5100 / 1280 / 3600
    result = dict(
        data=trials,
        prior=prior,
        compare=compare,
        ablations=audit["matched_ablations"],
        short_hours=short,
        long_hours=long,
        batch=batch,
        plan=plan,
    )
    data = json.dumps(result, ensure_ascii=False, allow_nan=False)
    (out / "combined.json").write_text(data)
    print(
        "Checks",
        sum(r["checks"] for r in trials),
        "new",
        sum(r["checks"] for r in audit["results"]),
    )
    print("batch gain", batch, "estimated hours", short, long)
    print(
        "MAE",
        [
            (k, sum(c["error"] for c in compare if c["alpha"] == k) / 3)
            for k in (0, 0.1, 0.3, 0.5)
        ],
    )
    template = Path(__file__).with_name("transfer_report.html")
    if template.exists():
        (out / "dashboard.html").write_text(
            template.read_text().replace("/*DATA*/null", data)
        )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
