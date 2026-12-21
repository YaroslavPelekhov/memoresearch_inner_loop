"""Read-only check of the DCLM transfer queue and its predeclared 275M prediction."""

import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def read(name, default=None):
    path = ROOT / name
    return json.loads(path.read_text()) if path.exists() else default


def exact_losses(row):
    # The trainer's console format rounds CE to 4 decimals. Never use these
    # rounded values when comparing two architectures that are almost tied.
    from tensorboard.backend.event_processing.event_file_loader import (
        RawEventFileLoader,
    )
    from tensorboard.compat.proto.event_pb2 import Event

    tag = "metrics/eval/LanguageCrossEntropy"
    events = {}
    for f in (ROOT / "runs" / row["job"]).rglob("events.out.tfevents.*"):
        for raw in RawEventFileLoader(str(f)).Load():
            if tag.encode() in raw:
                e = Event.FromString(raw)
                for v in e.summary.value:
                    if v.tag == tag:
                        events[e.step] = v.simple_value
    steps = [int(row["steps"]) * i // 4 for i in range(1, 5)]
    if sorted(events) != steps or any(
        not math.isclose(events[t], v, abs_tol=0.00006)
        for t, v in zip(steps, row["losses"], strict=True)
    ):
        raise ValueError(f"Check TensorBoard records for {row['job']}")
    return [events[t] for t in steps]


def current():
    state = read("status.json", {})
    job = state.get("job", "queue")
    report = dict(
        state=state, progress=read("progress.json"), failures=read("failures.json", [])
    )
    path = ROOT / "runs" / job / "train.log"
    if path.exists():
        log = path.read_text(errors="replace")
        for field, regex in {
            "steps_logged": r"\[batch=(\d+)/",
            "train_loss": r"Train loss/train/total: (\S+)",
            "validation_ce_rounded": r"Eval metrics/eval/LanguageCrossEntropy: (\S+)",
            "tokens_per_sec": r"Train throughput/tokens_per_sec: (\S+)",
        }.items():
            values = re.findall(regex, log)
            if values:
                report[field] = values[-1]
    return report


def completed():
    previous = read("reference.json", [])
    rows = read("scores.json", [])
    for r in rows:
        r["losses"] = exact_losses(r)
    prior = read("275M-prior.json")
    calibration = {}
    for row in rows:
        if prior and row["job"] == prior["test_job"]:
            measured = row["losses"][-1]
            calibration = {
                "loss": measured,
                "scenarios": [
                    dict(c, absolute_error=abs(measured - c["loss"]))
                    for c in prior["scenarios"]
                ],
            }

    def find(size, arm, lr):
        matches = [
            r
            for r in previous + rows
            if r["size"] == size
            and r["arm"] == arm
            and int(r["global_batch"]) == 80
            and float(r["lr"]) == lr
            and int(r["tokens"]) == 125829120
            and int(r["seed"]) == 2060
        ]
        if len(matches) == 1:
            return matches[0]["losses"][-1]

    comparisons = {}
    for size, lr in [("150M", 0.002), ("500M", 0.001)]:
        base, q, d, both = [
            find(size, arm, lr)
            for arm in ("canonical", "query_only", "decay_only", "idea_0005")
        ]
        if None not in [base, q, d, both]:
            comparisons[size] = dict(
                lr=lr,
                batch=80,
                query_gain=base - q,
                decay_gain=base - d,
                joint_gain=base - both,
                interaction=q + d - base - both,
            )
    return dict(results=rows, calibration=calibration, matched_ablations=comparisons)


if __name__ == "__main__":
    print(
        json.dumps(
            {**current(), **completed()}, ensure_ascii=False, indent=2, allow_nan=False
        )
    )
