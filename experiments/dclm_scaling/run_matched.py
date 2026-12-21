"""Paired DCLM study on the existing two-GPU worker pool. Default: plan only."""

import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import traceback

import run_ladder as pilot
import run_transfer
from transfer_status import exact_losses

ROOT = Path(__file__).resolve().parent
RATES = {
    "500M": (0.002, 0.0014, 0.0028),
    "275M": (0.002, 0.0028, 0.004),
    "150M": (0.002, 0.0028, 0.004),
}
PAIR = ("canonical", "decay_only")
BATCH = 48
SHORT = 125829120
LONG = 501350400


def make(size, arm, lr, long=False):
    tokens = LONG if long else SHORT
    steps, extra = divmod(tokens, 2048 * BATCH)
    if extra or steps % 4:
        raise ValueError("Incomplete evaluation interval")
    return dict(
        stage="retune" if long else "tune",
        size=size,
        arm=arm,
        seed=2061 if long else 2060,
        lr=lr,
        global_batch=BATCH,
        steps=steps,
        tokens=tokens,
        phase="long_pair" if long else "screen",
    )


def key(r):
    return (
        r["size"],
        r["arm"],
        float(r["lr"]),
        int(r["global_batch"]),
        int(r["seed"]),
        int(r["tokens"]),
    )


def short_plan(previous):
    old = {key(r) for r in previous}
    plan = []
    # First establish a common setting at every size, then bracket it.
    for index in range(3):
        for size, rates in RATES.items():
            for arm in (*PAIR, "query_only") if index == 0 else PAIR:
                job = make(size, arm, rates[index])
                if key(job) not in old:
                    plan.append(job)
    if len(plan) != 18:
        raise ValueError("Expected three prior canonical 48-batch controls")
    return plan


def select(rows):
    # Keep the common .002 anchor; choose the second LR by mean CE across
    # both arms. Never substitute a missing or divergent member of a pair.
    measured = {key(r): r["losses"][-1] for r in rows}
    plan = []
    for size, rates in RATES.items():
        scores = {}
        for lr in rates:
            losses = [measured.get(key(make(size, a, lr))) for a in PAIR]
            if all(v is not None and math.isfinite(v) for v in losses):
                scores[lr] = sum(losses) / 2
        ordered = sorted(scores, key=lambda lr: (lr != 0.002, scores[lr], lr))
        if 0.002 not in scores or len(ordered) < 2:
            raise RuntimeError(f"{size} needs complete short pairs")
        for lr in ordered[:2]:
            plan.extend(make(size, a, lr, True) for a in PAIR)
    return plan


def manifest(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def execute(previous, plan):
    done = []
    errors = []
    for stage in ["screen", "long_pair"]:
        if stage == "long_pair":
            plan = select(previous + done)
            manifest("long.tsv", plan)
        for job in plan:
            if (ROOT / "STOP").exists():
                pilot.status("queue", "paused", completed=len(done))
                return
            idx = len(done) + len(errors) + 1
            pilot.write(
                ROOT / "progress.json",
                dict(
                    total=30,
                    current=idx,
                    completed=len(done),
                    failed=len(errors),
                    row=job,
                ),
            )
            try:
                r = pilot.run(job)
                if len(r["ranks"]) != 2 or key(r) != key(job):
                    raise ValueError("Incomplete or mismatched run")
                r["losses"] = exact_losses(r)
                if not all(math.isfinite(x) for x in r["losses"]):
                    raise ValueError("Invalid validation loss")
            except Exception as exc:
                traceback.print_exc()
                if (ROOT / "STOP").exists():
                    pilot.status("queue", "paused", completed=len(done))
                    return
                errors.append(dict(index=idx, row=job, message=str(exc)))
                pilot.write(ROOT / "failures.json", errors)
                pilot.status("queue", "trial_failed", failure=errors[-1])
                # Fail closed on lease errors or consecutive failures.
                if (len(errors) >= 2 and errors[-2]["index"] == idx - 1) or not (
                    "failed with" in str(exc)
                    or "nonfinite" in str(exc)
                    or "check validation logs" in str(exc)
                ):
                    raise
                continue
            done.append(r)
            pilot.write(ROOT / "scores.json", done)
    final = dict(total=30, completed=len(done), failed=len(errors))
    pilot.write(ROOT / "progress.json", final)
    pilot.status("queue", "complete" if not errors else "partial", **final)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prev = json.loads((ROOT / "previous.json").read_text())
        jobs = short_plan(prev)
        run_transfer.validate(jobs)
        if (
            json.loads((ROOT / "corpus.json").read_text())["train"]["available_tokens"]
            < LONG
        ):
            raise ValueError("Insufficient train data")
        manifest("screen.tsv", jobs)
        print("Validated 18 screens + 12 conditional long runs", flush=True)
        if args.run:
            try:
                execute(prev, jobs)
            except Exception as exc:
                pilot.status("queue", "error", reason=str(exc))
                raise
