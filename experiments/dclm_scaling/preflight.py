"""Prepare and validate the DCLM transfer pilot. Never launches a trainer."""

import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
# hidden size, layers, intermediate size, GDN heads, reference parameter count
SIZES = {
    "150M": (640, 16, 1728, 4, 143846112),
    "500M": (1024, 32, 2752, 6, 502068512),
    "275M": (768, 28, 2048, 5, 277882322),
    "1B": (1536, 32, 4096, 10, 1071151072),
    "3B": (2304, 44, 6144, 14, 3018230428),
}
ARMS = {
    "canonical": (
        "canonical-baseline",
        "f979b87fcda9c73ce8bbe896eca31e01af0478407f3cd726d2e0ccabdbadd26a",
    ),
    "idea_0005": (
        "basin-diverse",
        "9be854a8cee680c39c8a6271604f465b978bb588928ee7e9f3c3cc8cbb6468dd",
    ),
    "idea_0014": (
        "structured-provenance",
        "8356f8afc8f4713a9c2e5bab740b4ee9fe39f5cba4b96bec6441d3323c69f675",
    ),
}


def base_config(size):
    width, layers, mlp, heads, count = SIZES[size]
    base = yaml.safe_load((ROOT / "autoresearch/config/dclm-140m.yaml").read_text())
    base["model"]["config_overrides"].update(
        hidden_size=width,
        intermediate_size=mlp,
        num_hidden_layers=layers,
        num_attention_heads=width // 64,
        num_key_value_heads=width // 64,
        linear_num_key_heads=heads,
        linear_num_value_heads=heads,
    )
    base.update(
        parameter_count_bounds=[(99 * count + 99) // 100, 101 * count // 100],
        minimum_gdn_layer_fraction=0.75,
        allow_zero_gdn_baseline=False,
        global_train_batch_size=160,
        device_train_microbatch_size=8,
        device_eval_batch_size=8,
        max_duration="3052ba",
        eval_interval="763ba",
        eval_subset_num_batches=128,
        run_name="${oc.env:RUN_NAME,transfer-" + size + "}",
    )
    base["optimizer"]["lr"] = 0.001
    return base


def prepare_arm(checkouts, out, arm):
    name, expected = ARMS[arm]
    code = (checkouts / name / "autoresearch/model/gdn.py").read_bytes()
    if hashlib.sha256(code).hexdigest() != expected:
        raise ValueError(f"{arm} differs from the frozen historical implementation")
    package = "transfer_" + arm
    folder = out / package
    folder.mkdir()
    (folder / "__init__.py").touch()
    (folder / "gdn.py").write_bytes(code)
    # Use the current depth-aware decoder for every arm, including the control.
    src = (ROOT / "autoresearch/model/hybrid_decoder.py").read_text()
    cls = "TransferDecoder_" + arm
    src = src.replace("from autoresearch.model.gdn import", "from .gdn import")
    src = src.replace("AutoresearchHybridDecoderLayer", cls)
    (folder / "decoder.py").write_text(src)
    return dict(
        decoder_layer_module=package + ".decoder",
        decoder_layer_type=cls,
        decoder_layer_kwargs={},
    )


def inspect_model(config, size, arm):
    from accelerate import init_empty_weights
    from autoresearch.architecture_contract import validate_gdn_architecture
    from llmfoundry.models.gigar.modelling_gigar import GigarConfig, LlamaForCausalLM

    cfg = GigarConfig.from_pretrained(config.model_path, init_device="cpu")
    for key, value in config.model.config_overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"Unknown Gigar parameter {key}")
        setattr(cfg, key, value)
    with init_empty_weights():
        model = LlamaForCausalLM(cfg)
    counts = validate_gdn_architecture(
        model, expected_decoder_layers=cfg.num_hidden_layers, minimum_fraction=0.75
    )
    module = importlib.import_module(cfg.decoder_layer_module)
    positions = [
        i
        for i, layer in enumerate(model.model.layers)
        if isinstance(layer.self_attn, module.AutoresearchGatedDeltaNet)
    ]
    if positions != [i for i in range(cfg.num_hidden_layers) if i % 4 != 3]:
        raise ValueError("Unexpected GDN placement or implementation")
    n = sum(p.numel() for p in model.parameters())
    lo, hi = config.parameter_count_bounds
    if not lo <= n <= hi or (arm == "canonical" and n != SIZES[size][-1]):
        raise ValueError(f"Parameter mismatch {size} {arm} {n}")
    io = (
        model.get_input_embeddings().weight.numel()
        + model.get_output_embeddings().weight.numel()
    )
    return dict(
        size=size,
        arm=arm,
        parameters=n,
        excluding_input_output=n - io,
        layers=counts.decoder_layers,
        gdn_layers=counts.gdn_layers,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--checkouts", type=Path, help="Build configs and verify the data split"
    )
    mode.add_argument(
        "--shapes",
        action="store_true",
        help="Inspect prepared models with the training interpreter",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    sys.path[:0] = [str(out), str(ROOT), str(ROOT / "vendor/llm-foundry")]
    if args.shapes:
        verify_shapes(out)
        return
    out.mkdir(parents=True, exist_ok=False)
    from omegaconf import OmegaConf

    from autoresearch.benchmark import (
        _apply_screen_contract,
        _dataset_capacity,
        _heldout_provenance,
    )
    from autoresearch.config_builder import write_effective_config

    for arm in ARMS:
        overlay = {"model": {"config_overrides": prepare_arm(args.checkouts, out, arm)}}
        (out / f"{arm}.yaml").write_text(yaml.safe_dump(overlay))
    rows = []
    for size in SIZES:
        base = out / f"{size}.yaml"
        base.write_text(yaml.safe_dump(base_config(size), sort_keys=False))
        for arm in ARMS if size in ("150M", "500M") else ["canonical"]:
            path = out / f"{size}-{arm}.yaml"
            write_effective_config(base, out / f"{arm}.yaml", path)
            _apply_screen_contract(path, batches=3052, eval_batches=128)
            config = OmegaConf.load(path)
            OmegaConf.resolve(config)
            if not rows:
                data = _dataset_capacity(path)
                held = _heldout_provenance(path)
                if not all(
                    data[k]
                    for k in (
                        "is_sufficient",
                        "has_complete_provenance",
                        "uses_distinct_samples",
                    )
                ):
                    raise ValueError("Insufficient or unverified DCLM data")
                if held["validation_samples"] < 2 * config.device_eval_batch_size * 128:
                    raise ValueError("Validation split too short")
                (out / "data.json").write_text(
                    json.dumps(dict(train=data, eval=held), indent=2)
                )
                signature = (
                    config.train_loader,
                    config.eval_loader,
                    config.max_duration,
                    config.global_train_batch_size,
                )
            if signature != (
                config.train_loader,
                config.eval_loader,
                config.max_duration,
                config.global_train_batch_size,
            ):
                raise ValueError("Inconsistent data contracts")
            rows.append((size, arm))
    (out / "models.json").write_text(json.dumps(rows))


def verify_shapes(out):
    from autoresearch.lmfoundry_compat import install

    install()
    from omegaconf import OmegaConf

    rows = []
    for size, arm in json.loads((out / "models.json").read_text()):
        config = OmegaConf.load(out / f"{size}-{arm}.yaml")
        OmegaConf.resolve(config)
        row = inspect_model(config, size, arm)
        print(row, flush=True)
        rows.append(row)
    with (out / "shapes.tsv").open("w") as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0], delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
