#!/usr/bin/env python3
"""Parameter sweep to measure GCR efficiency and quality."""

from __future__ import annotations

import argparse
import copy
import json
from itertools import product
from pathlib import Path
from typing import Dict, List

import yaml

from phase3.eval_runner import run_evaluation


def locate_retriever(config: Dict[str, object], gcr_name: str) -> Dict[str, object]:
    for retr in config["retrievers"]:
        if retr.get("name") == gcr_name:
            return retr
    raise ValueError(f"GCR retriever '{gcr_name}' not found in config.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run efficiency sweep for GCR retriever.")
    parser.add_argument("--config", type=Path, required=True, help="Base Phase 3 YAML config.")
    parser.add_argument("--gcr-name", type=str, default="gcr_optimized", help="Name of GCR retriever entry.")
    parser.add_argument("--output", type=Path, required=True, help="Path for aggregated summary JSON.")
    parser.add_argument("--particles", type=int, nargs="+", default=[200, 400, 800], help="Particle counts.")
    parser.add_argument("--max-steps", type=int, nargs="+", default=[64, 96, 128], help="Max steps per particle.")
    parser.add_argument("--random-jumps", type=float, nargs="+", default=[0.0, 0.05, 0.1], help="Random jump probabilities.")
    parser.add_argument("--gamma", type=float, nargs="+", default=[0.9, 0.95], help="Gamma values.")
    args = parser.parse_args()

    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    results: List[Dict[str, object]] = []

    for particles, max_steps, random_jump, gamma in product(args.particles, args.max_steps, args.random_jumps, args.gamma):
        cfg = copy.deepcopy(base_cfg)
        gcr_entry = locate_retriever(cfg, args.gcr_name)
        gcr_entry.setdefault("params", {})
        gcr_entry["params"].update(
            {
                "particles": particles,
                "max_steps": max_steps,
                "random_jump_prob": random_jump,
                "gamma": gamma,
            }
        )

        run_dir = args.output.parent / f"eff_p{particles}_s{max_steps}_r{random_jump}_g{gamma}"
        cfg["output_dir"] = str(run_dir)

        print(f"[Phase4] Efficiency sweep: N={particles}, steps={max_steps}, jump={random_jump}, gamma={gamma}")
        summary = run_evaluation_dict(cfg)
        summary_entry = {
            "particles": particles,
            "max_steps": max_steps,
            "random_jump_prob": random_jump,
            "gamma": gamma,
            "results": summary,
        }
        results.append(summary_entry)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Phase4] Wrote efficiency summary → {args.output}")


def run_evaluation_dict(config_dict: Dict[str, object]) -> Dict[str, object]:
    tmp_path = Path(".phase4_tmp_config.yaml")
    try:
        tmp_path.write_text(yaml.safe_dump(config_dict), encoding="utf-8")
        return run_evaluation(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
