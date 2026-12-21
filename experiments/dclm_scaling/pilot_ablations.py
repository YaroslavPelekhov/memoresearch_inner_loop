"""Generate two controlled variants of the frozen DCLM 0005 and four short-run configs."""

import csv
import hashlib
from pathlib import Path
import sys

import yaml


def splice(text, start, end, replace=""):
    assert text.count(start) == 1
    i = text.index(start)
    return text[:i] + replace + text[text.index(end, i) :]


def prepare(path):
    source = path / "configs/transfer_idea_0005"
    raw = (source / "gdn.py").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "9be854a8cee680c39c8a6271604f465b978bb588928ee7e9f3c3cc8cbb6468dd"
    )
    out = path / "ablation"
    out.mkdir(exist_ok=True)
    jobs = []
    for arm in ("query_only", "decay_only"):
        name = "transfer_" + arm
        module = out / name
        module.mkdir(exist_ok=True)
        (module / "__init__.py").touch()
        decoder = (
            (source / "decoder.py")
            .read_text()
            .replace("TransferDecoder_idea_0005", "TransferDecoder_" + arm)
        )
        (module / "decoder.py").write_text(decoder)
        code = raw.decode()
        if arm == "query_only":
            code = code.replace(
                "    Qwen3NextGatedDeltaNet,",
                "    FusedG,\n    Qwen3NextGatedDeltaNet,",
            )
            code = splice(
                code,
                "        base_rate =",
                '        if mode == "chunk":',
                "        g = FusedG.apply(a, self.A_log, self.dt_bias)\n\n",
            )
            code = splice(
                code,
                '        """Run the inherited',
                "        assert not use_cache",
                '        """Inject 0005 query innovation, keeping canonical decay."""\n',
            )
            code = code.replace(
                "GDN with bounded, content-dependent modulation of scalar decay.",
                "Query-only ablation of idea 0005.",
            )
            assert (
                "FusedG.apply" in code
                and "raw_innovation" in code
                and "base_rate" not in code
            )
        else:
            code = code.replace("            raw_q = q\n", "")
            code = splice(code, "            raw_qkv =", "            qkv, _ =")
            code = splice(code, "        # Keep query routing", "        b.sigmoid_()")
            assert (
                "raw_q" not in code
                and "FusedG" not in code
                and "g = -base_rate * modulation" in code
            )
        compile(code, str(module / "gdn.py"), "exec")
        (module / "gdn.py").write_text(code)
        for size, lr in [("150M", "0.002"), ("500M", "0.001")]:
            job = f"tune-{size}-idea_0005-lr{lr}-b80-s2060"
            config = yaml.safe_load((path / "runs" / job / "config.yaml").read_text())
            assert config["run_name"] == job and str(config["optimizer"]["lr"]) == lr
            assert (
                config["max_duration"] == "768ba"
                and config["global_train_batch_size"] == 80
            )
            cfg = config["model"]["config_overrides"]
            cfg.update(
                decoder_layer_module=name + ".decoder",
                decoder_layer_type="TransferDecoder_" + arm,
            )
            config["run_name"] = job.replace("idea_0005", arm)
            (out / f"{size}-{arm}.yaml").write_text(
                yaml.safe_dump(config, sort_keys=False)
            )
            jobs.append(
                ["tune", size, arm, 2060, lr, 80, 768, 125829120, "pilot_matched"]
            )
    with (out / "ablation.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow((path / "pilot.tsv").read_text().splitlines()[0].split("\t"))
        writer.writerows(jobs)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
