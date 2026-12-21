"""Verify run 28 offline. Use --resume ONLY after driver recovery and original dispatcher exit."""

import argparse
import csv
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import re
import statistics

import export_matched as export
import run_ladder as p
import run_matched as m
import yaml

root = Path(__file__).resolve().parent
job = "retune-150M-decay_only-lr0.002-b48-s2061"
run = root / "runs" / job


def check(x, why):
    if not x:
        raise ValueError(why)


def read(name):
    return json.loads((root / name).read_text())


def recover(row):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    check(
        (
            cfg["run_name"],
            cfg["seed"],
            cfg["global_train_batch_size"],
            cfg["max_duration"],
            cfg["optimizer"]["lr"],
            cfg["max_seq_len"],
        )
        == (job, 2061, 48, "5100ba", 0.002, 2048),
        "config mismatch",
    )
    log = (run / "train.log").read_text(errors="replace")
    check(
        log.count("12/21/2026 00:32:31 | INFO |  Done.") == 2
        and log.count("[Eval batch=128/128]") == 4,
        "missing end",
    )
    losses = [
        float(x)
        for x in re.findall(
            r"Eval metrics/eval/LanguageCrossEntropy:\s*([0-9.eE+-]+)", log
        )
    ]
    check(len(losses) == 4 and all(math.isfinite(x) for x in losses), "loss error")
    rates = [
        float(x)
        for x in re.findall(r"Train throughput/tokens_per_sec:\s*([0-9.]+)", log)
    ]
    check(
        len(rates) >= 10 and all(math.isfinite(x) and x > 0 for x in rates[-10:]),
        "throughput error",
    )
    with (run / "gpu.csv").open() as f:
        samples = [
            v
            for v in csv.reader(f)
            if len(v) == 5 and v[0][:19] <= "2026/12/21 00:32:31"
        ]
    start = dt.datetime.strptime(samples[0][0], "%Y/%m/%d %H:%M:%S.%f").replace(
        tzinfo=dt.timezone(dt.timedelta(hours=3))
    )
    end = start.replace(hour=0, minute=32, second=31, microsecond=0)
    peaks = [max(int(v[2]) for v in samples if int(v[1]) == i) for i in (0, 1)]
    r = dict(
        row,
        job=job,
        losses=losses,
        seconds=(end - start).total_seconds(),
        started=start.timestamp(),
        peak_mib=peaks,
        tokens_per_s=statistics.median(rates[-10:]),
        ranks=[],
        recovered=True,
        note="Eval verified against TensorBoard. NVIDIA UVM teardown blocked. Timing estimated from first GPU sample to Done, excludes stall. Peak from nvidia-smi. Rank atexit records unavailable.",
    )
    r["losses"] = m.exact_losses(r)
    check(all(math.isfinite(x) for x in r["losses"]), "Invalid TensorBoard values")
    return r


def plan():
    old = read("previous.json")
    rows = read("scores.json")
    jobs = m.short_plan(old) + m.select(old + rows[:18])
    check(
        27 <= len(rows) <= 30
        and len(jobs) == 30
        and jobs[27] == m.make("150M", "decay_only", 0.002, True),
        "unexpected plan",
    )
    for r, j in zip(rows, jobs):
        check(
            m.key(r) == m.key(j)
            and len(r["losses"]) == 4
            and all(math.isfinite(x) for x in r["losses"]),
            "bad prefix",
        )
    check(
        all(j["size"] == "150M" and j["lr"] == 0.004 for j in jobs[28:]), "invalid tail"
    )
    return rows, jobs


def resume():
    rows, jobs = plan()
    check(not (root / "STOP").exists(), "STOP present")
    check(
        not any(
            Path("/proc", str(pid)).exists()
            and str(root).encode() in Path("/proc", str(pid), "cmdline").read_bytes()
            for pid in (3593175, 3593229, 3593231)
        ),
        "previous training still alive",
    )
    for path in Path("/proc").glob("[0-9]*/task/[0-9]*/wchan"):
        try:
            state = path.read_text()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        check(not state.startswith("uvm_"), "UVM wait detected, check driver")
    if len(rows) == 27:
        rows.append(recover(jobs[27]))
        p.write(root / "scores.json", rows)
    export.snapshot()
    if len(rows) == 30:
        return
    (root / "matched.pid").write_text(str(os.getpid()) + "\n")
    try:
        for j in jobs[len(rows) :]:
            if (root / "STOP").exists():
                p.status("queue", "paused", completed=len(rows))
                return
            p.write(
                root / "progress.json",
                dict(
                    total=30,
                    completed=len(rows),
                    current=len(rows) + 1,
                    failed=0,
                    row=j,
                ),
            )
            r = p.run(j)
            check(len(r["ranks"]) == 2 and m.key(r) == m.key(j), "incomplete result")
            r["losses"] = m.exact_losses(r)
            check(all(math.isfinite(x) for x in r["losses"]), "invalid metrics")
            rows.append(r)
            p.write(root / "scores.json", rows)
            export.snapshot()
        final = dict(
            total=30,
            completed=len(rows),
            failed=0,
            recovered=sum(bool(r.get("recovered")) for r in rows),
        )
        p.write(root / "progress.json", final)
        p.status("queue", "complete", **final)
    except Exception as exc:
        p.status("queue", "error", reason=str(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    if parser.parse_args().resume:
        with (root / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            resume()
    else:
        rows, jobs = plan()
        result = recover(jobs[27])
        print(json.dumps(result, indent=2))
