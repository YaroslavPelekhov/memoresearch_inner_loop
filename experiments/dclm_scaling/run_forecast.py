"""A bounded follow-on queue for the DCLM matched study. Inspection is the default."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from forecast import forecast
import run_ladder as pilot
import run_matched as matched
import run_transfer
from transfer_status import exact_losses
import yaml

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "dclm-matched-20261220"


def jobs():
    first = matched.make("1B", "canonical", 0.002)
    return [
        dict(first, stage="profile", phase="memory", steps=32, tokens=32 * 48 * 2048),
        first,
        matched.make("1B", "canonical", 0.002, True),
        matched.make("500M", "query_only", 0.002, True),
        matched.make("275M", "query_only", 0.002, True),
    ]


def read(path):
    return json.loads(path.read_text())


def validate():
    frozen = read(ROOT / "forecast.json")
    calc = forecast()
    if (
        frozen["shared_alpha"] != calc["shared_alpha"]
        or len(frozen["predictions"]) != 2
    ):
        raise ValueError("Changed forecast")
    for f, c in zip(frozen["predictions"], calc["predictions"], strict=True):
        if (f["tokens"], f["seed"]) != (c["tokens"], c["seed"]) or abs(
            f["ce_1b"] - c["ce_1b"]
        ) > 1e-10:
            raise ValueError("Changed holdout target")
    for row in jobs():
        run_transfer.validate([row])
    cfg = yaml.safe_load((ROOT / "configs/1B-canonical.yaml").read_text())["model"][
        "config_overrides"
    ]
    if [
        cfg[k]
        for k in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "linear_num_key_heads",
            "linear_num_value_heads",
        )
    ] != [1536, 4096, 32, 24, 10, 10]:
        raise ValueError("Unexpected 1B dimensions")
    if read(ROOT / "corpus.json")["train"]["available_tokens"] < matched.LONG or not (
        ROOT / "mds"
    ).samefile(PREV / "mds"):
        raise ValueError("Training corpus mismatch")
    for file in (
        pilot.P / "vendor/llm-foundry/scripts/train/train.py",
        pilot.Z / "source/tools/zoology_worker_pool.py",
        pilot.D / "env-lmf/bin/python",
        PREV / "recover_28.py",
        PREV / "queue.lock",
    ):
        if not file.is_file():
            raise FileNotFoundError(file)
    return frozen


def stop():
    return any((path / "STOP").exists() for path in (PREV, ROOT))


def locked():
    with (PREV / "queue.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def uvm_blocked():
    # Avoid invoking CUDA or a new nvidia-smi while driver cleanup is blocked.
    for path in Path("/proc").glob("[0-9]*/task/[0-9]*/wchan"):
        try:
            if path.read_text().strip() in (
                "uvm_gpu_release",
                "uvm_gpu_retain_by_uuid",
                "uvm_va_space_destroy",
            ):
                return True
        except OSError:
            continue
    return False


def previous():
    rows = read(PREV / "scores.json")
    old = read(PREV / "previous.json")
    plan = matched.short_plan(old) + matched.select(old + rows[:18])
    if not 27 <= len(rows) <= 30:
        raise ValueError("Unexpected prior campaign")
    for r, j in zip(rows, plan):
        if (
            matched.key(r) != matched.key(j)
            or len(r["losses"]) != 4
            or not all(map(math.isfinite, r["losses"]))
        ):
            raise ValueError("Review prior result " + r["job"])
    return rows


def wait_for_matched(deadline):
    last = None
    while not stop():
        if time.time() > deadline:
            raise TimeoutError("Predecessor deadline expired")
        if locked():
            state = "waiting_for_matched"
        elif uvm_blocked():
            state = "waiting_for_driver"
        else:
            rows = previous()
            if len(rows) == 30:
                return rows
            # Recovery rechecks the original lock and verifies run 28 from TensorBoard.
            pilot.status("queue", "resuming_matched", completed=len(rows))
            subprocess.run(
                [sys.executable, "recover_28.py", "--resume"], cwd=PREV, check=True
            )
            if not stop() and len(previous()) != 30:
                raise RuntimeError("Matched campaign incomplete after recovery")
            continue
        if state != last:
            pilot.status("queue", state, predecessor=PREV.name)
            last = state
        time.sleep(20)
    return None


def score(r, prior, frozen):
    ce = r["losses"][-1]
    if r["size"] == "1B":
        (target,) = [
            x["ce_1b"]
            for x in frozen["predictions"]
            if (x["tokens"], x["seed"]) == (r["tokens"], r["seed"])
        ]
        return dict(
            prediction=target,
            error=ce - target,
            within_tolerance=abs(ce - target) <= frozen["max_abs_error_ce"],
        )
    key = matched.key(dict(r, arm="canonical"))
    (base,) = [x for x in prior if matched.key(x) == key]
    return dict(
        control=base["job"],
        gain_ce=base["losses"][-1] - ce,
        wall_ratio=r["seconds"] / base["seconds"],
    )


def execute(frozen, deadline):
    prior = wait_for_matched(deadline)
    if prior is None:
        pilot.status("queue", "paused")
        return
    done = []
    memory_limit = None
    skipped = []
    for idx, row in enumerate(jobs(), 1):
        if stop():
            pilot.status("queue", "paused", completed=len(done))
            return
        pilot.write(
            ROOT / "progress.json",
            dict(current=idx, total=5, skipped=skipped, row=row, completed=len(done)),
        )
        if memory_limit and row["size"] == "1B":
            skipped.append(row)
            continue
        try:
            r = pilot.run(row)
        except RuntimeError as exc:
            name = f"{row['stage']}-1B-canonical-lr0.002-b48-s{row['seed']}"
            log = ROOT / "runs" / name / "train.log"
            if (
                row["size"] != "1B"
                or "failed with" not in str(exc)
                or not log.is_file()
                or "CUDA out of memory" not in log.read_text(errors="replace")
                or uvm_blocked()
            ):
                raise
            memory_limit = f"CUDA out of memory in {name}"
            skipped.append(row)
            pilot.write(ROOT / "memory-limit.json", dict(reason=memory_limit, row=row))
            continue
        if matched.key(r) != matched.key(row) or sorted(
            x["rank"] for x in r["ranks"]
        ) != [0, 1]:
            raise ValueError("Incomplete or mismatched ranks")
        if row["stage"] == "profile":
            if max(r["peak_mib"]) > 135000:
                memory_limit = "1B profile exceeded 135000 MiB"
                pilot.write(
                    ROOT / "memory-limit.json", dict(reason=memory_limit, row=row)
                )
        else:
            r["losses"] = exact_losses(r)
            if len(r["losses"]) != 4 or not all(map(math.isfinite, r["losses"])):
                raise ValueError("Check CE")
            r["comparison"] = score(r, prior, frozen)
        done.append(r)
        pilot.write(ROOT / "scores.json", done)
    tests = [
        x["comparison"]["within_tolerance"]
        for x in done
        if x["size"] == "1B" and x["stage"] != "profile"
    ]
    pilot.write(
        ROOT / "progress.json", dict(completed=len(done), total=5, skipped=skipped)
    )
    pilot.status(
        "queue",
        "partial" if skipped else "complete",
        profile=sum(x["stage"] == "profile" for x in done),
        measured=sum(x["stage"] != "profile" for x in done),
        memory_limit=memory_limit,
        forecast_pass=all(tests) if len(tests) == 2 else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    frozen = validate()
    if not args.run:
        print(
            json.dumps(
                dict(
                    jobs=jobs(),
                    matched=len(previous()),
                    locked=locked(),
                    uvm_blocked=uvm_blocked(),
                ),
                indent=2,
            )
        )
    else:
        with (ROOT / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (ROOT / "runs").mkdir(exist_ok=True)
            (ROOT / "forecast.pid").write_text(str(os.getpid()))
            deadline = ROOT / "deadline.json"
            if not deadline.exists():
                pilot.write(deadline, time.time() + 86400)
            try:
                execute(frozen, read(deadline))
            except Exception as exc:
                pilot.status("queue", "error", reason=str(exc))
                raise
