"""Follow-up DCLM run. Uses the pilot's two-device cooperative lease and trainer."""

import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import traceback

import run_ladder as pilot
import yaml

ROOT = Path(__file__).resolve().parent
TOKENS = 125829120


def jobs():
    def row(phase, size, lr, batch=80, arm="canonical"):
        steps, extra = divmod(TOKENS, batch * 2048)
        if extra or steps % 4 or batch % 16:
            raise ValueError("Check batch and token budget")
        return dict(
            stage="tune",
            size=size,
            arm=arm,
            seed=2060,
            lr=lr,
            global_batch=batch,
            steps=steps,
            tokens=TOKENS,
            phase=phase,
        )

    for size, rates in [("500M", (0.0014, 0.002)), ("150M", (0.0028, 0.004))]:
        for lr in rates:
            yield row("baseline_lr", size, lr)
    for size, lr in [("500M", 0.001), ("150M", 0.002)]:
        yield row("baseline_batch", size, lr, 48)
    # Reuse the exact pilot recipes to isolate the two mechanisms of 0005.
    for arm in ("query_only", "decay_only"):
        for size, lr in [("150M", 0.002), ("500M", 0.001)]:
            yield row("ablation", size, lr, arm=arm)
    for batch in (80, 48):
        for lr in (0.001, 0.0014, 0.002, 0.0028):
            yield row("intermediate", "275M", lr, batch)


def validate(plan):
    corpus = json.loads((ROOT / "corpus.json").read_text())
    if (
        not corpus["train"]["is_sufficient"]
        or corpus["train"]["available_tokens"] < TOKENS
    ):
        raise ValueError("Corpus insufficient")
    for r in plan:
        cfg = yaml.safe_load(
            (ROOT / "configs" / f"{r['size']}-{r['arm']}.yaml").read_text()
        )
        model = cfg["model"]["config_overrides"]
        assert model["decoder_layer_module"] == "transfer_" + r["arm"] + ".decoder"
        assert (ROOT / "configs" / ("transfer_" + r["arm"]) / "gdn.py").is_file()
        assert cfg["device_train_microbatch_size"] == 8 and cfg["max_seq_len"] == 2048
        assert (
            cfg["eval_subset_num_batches"] == 128 and cfg["device_eval_batch_size"] == 8
        )
        assert cfg["save_folder"] is None and not cfg["autoresume"]
        assert cfg["scheduler"]["schedule_rows"] == [
            [0.1, 1, "linear"],
            [0.9, 1, "linear"],
            [1, 0, "cosine"],
        ]
    assert len(
        {(r["size"], r["arm"], r["lr"], r["global_batch"]) for r in plan}
    ) == len(plan)


def campaign(plan):
    scores, errors = [], []
    for index, row in enumerate(plan, 1):
        if (ROOT / "STOP").exists():
            pilot.status("queue", "paused", trials=len(scores))
            return
        pilot.write(
            ROOT / "progress.json",
            dict(
                current=index,
                total=len(plan),
                row=row,
                completed=len(scores),
                failed=len(errors),
            ),
        )
        try:
            result = pilot.run(row)
            if (
                len(result["ranks"]) != 2
                or len(result["losses"]) != 4
                or not all(math.isfinite(x) for x in result["losses"])
            ):
                raise ValueError("Incomplete metrics")
        except Exception as exc:
            traceback.print_exc()
            if (ROOT / "STOP").exists():
                pilot.status("queue", "paused", trials=len(scores))
                return
            errors.append(dict(index=index, row=row, reason=str(exc)))
            pilot.write(ROOT / "failures.json", errors)
            pilot.status("queue", "trial_failed", failure=errors[-1])
            # An isolated divergent recipe must not strand the other experiments.
            if not (
                ROOT
                / "runs"
                / f"tune-{row['size']}-{row['arm']}-lr{row['lr']:g}-b{row['global_batch']}-s2060"
                / "train.log"
            ).exists():
                raise
            if len(errors) >= 2 and errors[-2]["index"] == index - 1:
                raise
            continue
        scores.append(result)
        pilot.write(ROOT / "scores.json", scores)
    final = dict(total=len(plan), completed=len(scores), failed=len(errors))
    pilot.write(ROOT / "progress.json", final)
    pilot.status("queue", "complete" if not errors else "partial", **final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = list(jobs())
        validate(plan)
        with (ROOT / "transfer.tsv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=plan[0], delimiter="\t")
            writer.writeheader()
            writer.writerows(plan)
        print(f"Validated {len(plan)} trials", flush=True)
        if args.run:
            try:
                campaign(plan)
            except Exception as exc:
                pilot.status("queue", "error", reason=str(exc))
                raise
