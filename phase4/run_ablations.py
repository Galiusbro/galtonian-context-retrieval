#!/usr/bin/env python3
"""Run GCR ablation experiments based on a Phase 3 evaluation config."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List

import yaml

from phase3.eval_runner import run_evaluation


ABLATION_VARIANTS: Dict[str, Dict[str, object]] = {
    "full": {"params": {}},
    "alpha_zero": {"params": {"alpha": 0.0}},
    "beta_zero": {"params": {"beta": 0.0}},
    "no_decay": {"params": {"gamma": 1.0}},
    "random_walk": {"params": {"alpha": 0.0, "beta": 0.0, "random_jump_prob": 1.0}},
    "topk_selection": {"params": {"threshold_k": -999.0, "min_contexts": 1}},
}


def locate_retriever(config: Dict[str, object], gcr_name: str) -> Dict[str, object]:
    for retr in config["retrievers"]:
        if retr.get("name") == gcr_name:
            return retr
    raise ValueError(f"GCR retriever '{gcr_name}' not found in config.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 GCR ablations.")
    parser.add_argument("--config", type=Path, required=True, help="Base Phase 3 YAML config.")
    parser.add_argument("--gcr-name", type=str, default="gcr_optimized", help="Name of GCR retriever entry.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to store ablation outputs.")
    args = parser.parse_args()

    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    gcr_entry = locate_retriever(base_cfg, args.gcr_name)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_index: Dict[str, Dict[str, object]] = {}

    for variant, patch in ABLATION_VARIANTS.items():
        cfg = copy.deepcopy(base_cfg)
        gcr_variant = locate_retriever(cfg, args.gcr_name)
        gcr_variant.setdefault("params", {})
        gcr_variant["params"].update(patch.get("params", {}))

        variant_dir = args.output_dir / variant
        cfg["output_dir"] = str(variant_dir)
        variant_dir.mkdir(parents=True, exist_ok=True)

        print(f"[Phase4] Running ablation '{variant}' → {variant_dir}")
        summary = run_evaluation_dict(cfg)
        summary_index[variant] = summary

    index_path = args.output_dir / "ablations_summary.json"
    index_path.write_text(json.dumps(summary_index, indent=2), encoding="utf-8")
    print(f"[Phase4] Wrote ablation index → {index_path}")


def run_evaluation_dict(config_dict: Dict[str, object]) -> Dict[str, object]:
    tmp_path = Path(".phase4_tmp_config.yaml")
    try:
        tmp_path.write_text(yaml.safe_dump(config_dict), encoding="utf-8")
        return run_evaluation(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
