"""Reconcile speed monitor, wall-clock batch times and GPU telemetry."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import yaml


def extract(folder):
    config = yaml.safe_load((folder / "config.yaml").read_text())
    metrics = {}
    for path in sorted(folder.rglob("events.out.tfevents.*")):
        events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
        for key in (
            "time/batch",
            "throughput/tokens_per_sec",
            "loss/train/total",
            "time/train",
            "time/token",
            "metrics/eval/LanguageCrossEntropy",
        ):
            if key in events.Tags()["scalars"]:
                metrics.setdefault(key, {}).update(
                    {e.step: e for e in events.Scalars(key)}
                )
    losses = metrics["loss/train/total"]
    times = [x.wall_time for _, x in sorted(losses.items())]
    n = len(times)
    if n < 12:
        raise ValueError(f"Only {n} steps found")
    duration = times[-1] - times[-11]
    tokens = config["global_train_batch_size"] * config["max_seq_len"]
    with (folder / "gpu.csv").open() as f:
        samples = [row for row in csv.reader(f) if len(row) == 5]
    peaks = [max(int(row[2]) for row in samples if int(row[1]) == i) for i in range(2)]
    rates = [x.value for _, x in sorted(metrics["throughput/tokens_per_sec"].items())]
    rows = [
        dict(
            step=i + 1,
            wall_seconds=t.wall_time,
            loss=t.value,
            seconds_since_previous=(t.wall_time - times[i - 1] if i else None),
        )
        for i, (_, t) in enumerate(sorted(losses.items()))
    ]
    with (folder / "steps.tsv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0], delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        steps=n,
        tokens=n * tokens,
        last10_seconds_per_step=duration / 10,
        last10_tokens_per_second=10 * tokens / duration,
        speed_monitor_median=median(rates[-10:]),
        peak_mib=peaks,
        first_train_loss=rows[0]["loss"],
        last_train_loss=rows[-1]["loss"],
    )
    if (folder / "result.json").is_file():
        rec = json.loads((folder / "result.json").read_text())
        summary.update(
            wall_seconds=rec["seconds"],
            seconds_to_first_step=times[0] - rec["started"],
            ranks=rec["ranks"],
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(extract(parser.parse_args().folder), indent=2, allow_nan=False))
