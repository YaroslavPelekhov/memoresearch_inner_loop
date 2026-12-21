"""Cooperatively schedule the two-GPU DCLM transfer pilot on the shared queue."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parent
D = ROOT.parent
P = D / "dclm-ladder-preflight.rQWaqYj0"
Z = D / "zoology-mqar-structural-lineage-20261218"
H = D / "irc-response-pilot-dclm-1b-v1"
sys.path.insert(0, str(Z / "source/tools"))


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def status(name, state, **kw):
    d = dict(job=name, status=state, time=time.strftime("%F %T %Z"), **kw)
    write(ROOT / "status.json", d)
    print(d, flush=True)


@contextmanager
def pair(name, estimate):
    from zoology_worker_pool import WorkerPool

    pool = WorkerPool(Z / "worker-pool", 2, ["auto"])
    jobs = [
        dict(
            id=f"{name}-rank{i}",
            order=i,
            estimate=estimate,
            # The pool limits each GPU to one running job. Waiting MQAR parents
            # retain a CUDA context after their eligibility probe.
            exclusive_device=False,
            memory_gib=100,
        )
        for i in range(2)
    ]
    leases = []
    try:
        pool.publish(jobs)
        status(name, "queued")
        start = time.monotonic()
        for job in jobs:
            while not (lease := pool.acquire(job["id"])):
                if time.monotonic() - start > 3600 or (ROOT / "STOP").exists():
                    raise RuntimeError("queue wait interrupted")
                time.sleep(3)
            leases.append(lease)
            status(name, "reserved", devices=[gpu for _, gpu in leases])
        if {gpu for _, gpu in leases} != {"0", "1"}:
            raise RuntimeError("unexpected device IDs")
        for _ in range(45):
            pids = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0,1",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            with pool.state() as data:
                waiting = {e["pid"] for e in data["owners"].values() if e["jobs"]}
                running = {e["pid"] for e in data["running"].values()}
            if running != {os.getpid()}:
                raise RuntimeError("Another active job was admitted on the pair")
            contexts = [line.split(",") for line in pids.splitlines() if line.strip()]
            if all(int(pid) in waiting and int(mib) < 1024 for pid, mib in contexts):
                if contexts:
                    print("Idle queued contexts, PID and MiB", contexts, flush=True)
                break
            time.sleep(2)
        else:
            raise RuntimeError("unexpected users on the reserved pair")
        yield
    finally:
        for token, _ in leases:
            pool.release(token)
        pool.close()


def run(row):
    size, arm, stage = row["size"], row["arm"], row["stage"]
    lr, batch, steps = float(row["lr"]), int(row["global_batch"]), int(row["steps"])
    seed = int(row["seed"])
    name = f"{stage}-{size}-{arm}-lr{lr:g}-b{batch}-s{seed}"
    run_dir = ROOT / "runs" / name
    result = run_dir / "result.json"
    if result.exists():
        return json.loads(result.read_text())
    if (run_dir / "train.log").exists():
        raise RuntimeError(f"Inspect unfinished attempt in {run_dir} before retrying")
    run_dir.mkdir(exist_ok=True)
    spec = yaml.safe_load((ROOT / "configs" / f"{size}-{arm}.yaml").read_text())
    assert batch * 2048 * steps == int(row["tokens"]) and batch % 16 == 0
    spec.update(
        seed=seed,
        global_train_batch_size=batch,
        max_duration=f"{steps}ba",
        eval_interval=f"{steps // 4}ba",
        run_name=name,
        console_log_interval="1ba" if stage == "profile" else "10ba",
    )
    spec["optimizer"]["lr"] = lr
    spec["train_loader"]["num_workers"] = 4
    if stage == "profile":
        spec.pop("eval_loader")
        spec.pop("eval_loader_metric_names")
        spec.update(eval_interval=0, eval_subset_num_batches=-1)
    cfg = run_dir / "config.yaml"
    cfg.write_text(yaml.safe_dump(spec, sort_keys=False))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0,1",
        OMP_NUM_THREADS="1",
        NCCL_P2P_DISABLE="1",
        HF_HUB_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        AUTORESEARCH_RUN_ROOT=str(run_dir),
        RUN_NAME=name,
        DCLM_MDS_PATH=str(ROOT / "mds"),
        DCLM_TRAIN_SPLIT="train",
        DCLM_SCREEN_MDS_PATH=str(ROOT / "mds"),
        DCLM_SCREEN_VALIDATION_SPLIT="validation",
        DCLM_TOKENIZER=str(D / "data/model-template-gpt-neox-140m"),
        DCLM_MODEL_PATH=str(D / "data/model-template-gpt-neox-140m"),
        DCLM_EVAL_CACHE_PATH=str(ROOT / "cache"),
        DCLM_CORE_PATH=str(D / "data/dclm-core"),
        PYTHONPATH=":".join(
            map(
                str,
                [H / "package/compat", ROOT / "configs", P, P / "vendor/llm-foundry"],
            )
        ),
    )
    env["LIBRARY_PATH"] = (
        "/usr/local/cuda/targets/x86_64-linux/lib/stubs:/usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs:"
        + env.get("LIBRARY_PATH", "")
    )
    cmd = [
        str(D / "env-lmf/bin/python"),
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        "2",
        str(ROOT / "worker_entry.py"),
        str(P / "vendor/llm-foundry/scripts/train/train.py"),
        str(cfg),
    ]
    with pair(
        name, 70 + int(row["tokens"]) / ({"1B": 40000, "500M": 45000}.get(size, 120000))
    ):
        status(name, "training", pid=os.getpid(), steps=steps)
        before = time.time()
        with (
            (run_dir / "gpu.csv").open("w") as mem,
            (run_dir / "train.log").open("w") as log,
        ):
            mon = subprocess.Popen(
                [
                    "nvidia-smi",
                    "-i",
                    "0,1",
                    "--query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                    "-l",
                    "1",
                ],
                stdout=mem,
            )
            proc = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=P,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                rc = proc.wait(timeout=12 * 3600)
            finally:
                if proc is not None and proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait()
                mon.terminate()
                mon.wait()
        elapsed = time.time() - before
    if rc:
        raise RuntimeError(f"{name} failed with {rc}, see {run_dir}/train.log")
    log = (run_dir / "train.log").read_text(errors="replace")
    rates = [
        float(x)
        for x in re.findall(r"Train throughput/tokens_per_sec:\s*([0-9.]+)", log)
    ]
    losses = [
        float(x)
        for x in re.findall(
            r"Eval metrics/eval/LanguageCrossEntropy:\s*([0-9.eE+-]+)", log
        )
    ]
    gpu = [
        sample.split(",")
        for sample in (run_dir / "gpu.csv").read_text().splitlines()
        if sample.count(",") == 4
    ]
    peaks = [
        max(int(sample[2]) for sample in gpu if int(sample[1]) == i) for i in range(2)
    ]
    if not rates:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )

        for path in run_dir.rglob("events.out.tfevents.*"):
            events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
            if "throughput/tokens_per_sec" in events.Tags()["scalars"]:
                rates.extend(
                    event.value for event in events.Scalars("throughput/tokens_per_sec")
                )
    if not rates or not math.isfinite(rates[-1]) or rates[-1] <= 0:
        raise RuntimeError("check throughput logs")
    if stage != "profile" and (
        len(losses) != 4 or not all(math.isfinite(x) for x in losses)
    ):
        raise RuntimeError("check validation logs")
    train_losses = re.findall(r"Train loss/train/total:\s*(\S+)", log)
    if any(not math.isfinite(float(x)) for x in train_losses):
        raise RuntimeError("nonfinite training loss")
    rec = dict(
        row,
        job=name,
        seconds=elapsed,
        started=before,
        peak_mib=peaks,
        tokens_per_s=statistics.median(rates[-10:]),
        losses=losses,
        ranks=[json.loads(f.read_text()) for f in sorted(run_dir.glob("peak-*.json"))],
    )
    write(result, rec)
    status(name, "done", metrics=rec)
    return rec


def schedule(rows):
    # Compare both batch sizes consecutively at a given LR.
    for size in ("500M", "150M"):
        for arm in ("canonical", "idea_0005", "idea_0014"):
            group = [r for r in rows if r["size"] == size and r["arm"] == arm]
            yield next(r for r in group if r["stage"] == "profile")
            center = 0.0007 if size == "500M" else 0.001
            yield from sorted(
                (r for r in group if r["stage"] == "tune"),
                key=lambda r: (
                    abs(float(r["lr"]) - center),
                    float(r["lr"]),
                    -int(r["global_batch"]),
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run the pilot grid, excluding retuning and confirmations",
    )
    parser.add_argument(
        "--require-profile",
        action="store_true",
        help="Only continue from an existing successful baseline profile",
    )
    args = parser.parse_args()
    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (ROOT / "pilot.tsv").open() as f:
            jobs = list(schedule(list(csv.DictReader(f, delimiter="\t"))))
        if (
            args.require_profile
            and not (
                ROOT / "runs/profile-500M-canonical-lr0.001-b160-s2060/result.json"
            ).exists()
        ):
            raise RuntimeError("500M profile not confirmed")
        if not (ROOT / "corpus.json").is_file():
            raise RuntimeError("Missing corpus verification")
        if not args.tune:
            jobs = jobs[:1]
        scores = []
        for i, row in enumerate(jobs):
            if (ROOT / "STOP").exists():
                status("queue", "paused")
                return
            try:
                rec = run(row)
            except Exception as exc:
                status("queue", "error", row=row, message=str(exc))
                raise
            if row["stage"] == "profile":
                if max(rec["peak_mib"]) > 135000:
                    raise RuntimeError("Review memory headroom before proceeding")
            else:
                scores.append(rec)
                write(ROOT / "scores.json", scores)
                if (
                    i + 1 < len(jobs)
                    and time.time() - rec["started"] - rec["seconds"] < 5
                ):
                    # Let waiting MQAR probes acquire the cards between trials.
                    time.sleep(65)
        status(
            "queue", "complete", profiles=len(jobs) - len(scores), trials=len(scores)
        )


if __name__ == "__main__":
    main()
