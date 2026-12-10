"""Reproducible CLI entry point for the CVRP solver (no browser required).

Usage:
    .venv/bin/python solve_cli.py Instance_1.vrp --time-limit 30 --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vrp_io import load_vrp_file
from solver import solve_cvrp


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve a standard CVRP .vrp instance.")
    parser.add_argument("vrp_path", type=str, help="Path to .vrp instance file")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=30.0,
        help="Maximum wall-clock optimization time in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=None,
        help="Optional capacity override for what-if scenarios",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write full JSON result",
    )
    args = parser.parse_args()

    instance = load_vrp_file(args.vrp_path)
    result = solve_cvrp(
        instance,
        time_limit_sec=args.time_limit,
        seed=args.seed,
        capacity_override=args.capacity,
    )

    print(f"Instance        : {result.instance_name} ({instance.dimension - 1} customers)")
    print(f"Capacity        : {result.capacity_used}")
    print(f"Feasible        : {result.validation.is_feasible}")
    if not result.validation.is_feasible:
        print(f"Errors          : {result.validation.errors}")
    print(f"Total Distance  : {result.total_distance}")
    print(f"Vehicles Used   : {result.num_vehicles}")
    print(f"Best Found At   : {result.best_found_sec:.3f}s")
    print(f"Elapsed Time    : {result.elapsed_sec:.3f}s (limit: {result.time_limit_sec:.1f}s)")
    print(f"ILS Iterations  : {result.iterations}")
    print(f"Improvements    : {len(result.convergence_history)}")

    if args.json_out:
        payload = {
            "instance_name": result.instance_name,
            "feasible": result.validation.is_feasible,
            "total_distance": result.total_distance,
            "num_vehicles": result.num_vehicles,
            "best_found_sec": result.best_found_sec,
            "elapsed_sec": result.elapsed_sec,
            "time_limit_sec": result.time_limit_sec,
            "seed": result.seed,
            "capacity_used": result.capacity_used,
            "iterations": result.iterations,
            "convergence_history": [
                {
                    "elapsed_sec": p.elapsed_sec,
                    "total_distance": p.total_distance,
                    "num_vehicles": p.num_vehicles,
                }
                for p in result.convergence_history
            ],
            "routes": [list(r) for r in result.routes_node_ids],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
