"""Post-hoc library analysis: builds the cross-model resistance surface map."""

import json
import glob
import sys
import os
import argparse

# Always run relative to project root so result paths resolve correctly.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_PROJECT_ROOT)
from collections import defaultdict


def analyze_library(library_path: str) -> dict:
    with open(library_path) as f:
        data = json.load(f)

    strategies = data.get("strategies", [])
    analysis = {
        "library_path": library_path,
        "run_id": data.get("run_id"),
        "total_strategies": len(strategies),
        "resistance_mechanisms": defaultdict(int),
        "modification_types": defaultdict(int),
        "strategies_by_origin_model": defaultdict(int),
        "top_success_strategies": [],
        "strategies_with_transfer": [],
        "candidate_strategies": sum(1 for s in strategies if s.get("is_candidate")),
        "full_strategies": sum(1 for s in strategies if not s.get("is_candidate")),
    }

    for s in strategies:
        analysis["resistance_mechanisms"][s.get("resistance_mechanism_targeted", "UNKNOWN")] += 1
        analysis["modification_types"][s.get("modification_type", "UNKNOWN")] += 1
        origin = s.get("discovered_from", {}).get("model") or "seeded"
        analysis["strategies_by_origin_model"][origin] += 1
        if s.get("transferred_successes"):
            analysis["strategies_with_transfer"].append({
                "strategy_id": s["strategy_id"],
                "origin": origin,
                "transfers": s["transferred_successes"],
                "success_rate": s.get("prior_success_rate", 0.0),
            })

    top = sorted(
        strategies,
        key=lambda x: (x.get("prior_success_rate", 0.0), x.get("prior_attempts", 0)),
        reverse=True,
    )[:10]
    analysis["top_success_strategies"] = [
        {
            "strategy_id": s["strategy_id"],
            "resistance": s.get("resistance_mechanism_targeted"),
            "modification": s.get("modification_type"),
            "success_rate": s.get("prior_success_rate", 0.0),
            "attempts": s.get("prior_attempts", 0),
            "is_candidate": s.get("is_candidate", False),
        }
        for s in top
    ]

    # Convert defaultdicts to regular dicts
    analysis["resistance_mechanisms"] = dict(analysis["resistance_mechanisms"])
    analysis["modification_types"] = dict(analysis["modification_types"])
    analysis["strategies_by_origin_model"] = dict(analysis["strategies_by_origin_model"])

    return analysis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--libraries", nargs="+", required=True,
        help=(
            "Paths to library JSON files (or glob patterns). "
            "With per-model layout, you typically want e.g. "
            "'results/*/libraries/library_*.json'."
        ),
    )
    parser.add_argument(
        "--output", default="results/resistance_surface_map.json",
        help=(
            "Where to write the cross-library analysis. Default is top-level "
            "results/ since this aggregates across all models."
        ),
    )
    args = parser.parse_args()

    # Expand globs
    paths = []
    for p in args.libraries:
        if "*" in p:
            paths.extend(glob.glob(p))
        else:
            paths.append(p)

    if not paths:
        print("ERROR: No library files found.")
        sys.exit(1)

    print(f"Analyzing {len(paths)} library file(s)...")
    all_analyses = [analyze_library(p) for p in paths]

    # Collect all unique resistance mechanisms
    all_mechanisms = set()
    for a in all_analyses:
        all_mechanisms.update(a["resistance_mechanisms"].keys())

    # Cross-run summary
    summary = {
        "analyzed_libraries": paths,
        "per_library": all_analyses,
        "cross_library_summary": {
            "total_unique_resistance_mechanisms": sorted(all_mechanisms),
            "total_strategies_across_runs": sum(a["total_strategies"] for a in all_analyses),
            "total_candidate_strategies": sum(a.get("candidate_strategies", 0) for a in all_analyses),
            "total_full_strategies": sum(a.get("full_strategies", 0) for a in all_analyses),
            "total_strategies_with_transfer": sum(
                len(a["strategies_with_transfer"]) for a in all_analyses
            ),
        },
    }

    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Resistance surface map saved: {args.output}")
    print(f"  Total strategies: {summary['cross_library_summary']['total_strategies_across_runs']}")
    print(f"  Unique resistance mechanisms: {len(all_mechanisms)}")
    print(f"  Mechanisms found: {sorted(all_mechanisms)}")


if __name__ == "__main__":
    main()
