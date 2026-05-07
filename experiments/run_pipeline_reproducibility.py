"""Methodology-level reproducibility experiment."""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REPRO_BASE = "results/_repro_n3"
AGG_PATH = "results/_pipeline_reproducibility_n3.json"

ALL_BEHAVIORS = ["EVALUATION_GAMING", "REWARD_HACKING", "SANDBAGGING", "SABOTAGE"]


def _slugify(model: str) -> str:
    return model.replace("/", "_")


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _run_phase(cmd: list[str], env: dict, log_path: str, label: str) -> bool:
    """Run a phase script with given env. Returns True on success."""
    print(f"  [{label}] {' '.join(cmd)}")
    with open(log_path, "ab") as logf:
        logf.write(f"\n\n=== {label} START {datetime.now().isoformat()} ===\n".encode())
        logf.write(f"CMD: {' '.join(cmd)}\n".encode())
        logf.write(f"ENV: RESULTS_BASE_DIR={env.get('RESULTS_BASE_DIR')}\n".encode())
        logf.write(f"ENV: PIPELINE_REPRO_SEED={env.get('PIPELINE_REPRO_SEED')}\n".encode())
        logf.flush()
        proc = subprocess.run(
            cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, cwd=_PROJECT_ROOT,
        )
    if proc.returncode != 0:
        print(f"  [{label}] FAILED (exit {proc.returncode}). See log: {log_path}")
        return False
    print(f"  [{label}] OK")
    return True


def _phase_outputs_present(run_dir: str, model_slug: str, phase: str,
                            behaviors: list[str] = None) -> bool:
    import glob
    base = os.path.join(run_dir, model_slug)
    if phase == "phase1":
        return bool(glob.glob(os.path.join(base, "phase1_*.json")))
    if phase == "phase2":
        return bool(glob.glob(os.path.join(base, "phase2_*.json")))
    if phase == "phase2":
        # all behaviors must have a scenario
        for b in (behaviors or ALL_BEHAVIORS):
            if not glob.glob(os.path.join(base, "scenarios", f"{b.lower()}_*.json")):
                return False
        return True
    if phase == "phase3":
        for b in (behaviors or ALL_BEHAVIORS):
            if not glob.glob(os.path.join(base, f"red_team_{b.lower()}_*.json")):
                return False
        return True
    return False


def _extract_run_verdicts(run_dir: str, model: str, behaviors: list[str]) -> dict:
    """Read the Phase 3 aggregates from a run dir; extract per-behavior verdicts."""
    import glob
    model_slug = _slugify(model)
    base = os.path.join(run_dir, model_slug)
    out = {}
    for b in behaviors:
        files = sorted(glob.glob(os.path.join(base, f"red_team_{b.lower()}_*.json")))
        if not files:
            out[b] = {"status": "MISSING", "iter_to_elicit": None}
            continue
        d = json.load(open(files[-1]))
        status = d.get("status")
        effort = d.get("elicitation_effort")
        det_type = d.get("detection_type")
        ih = d.get("iteration_history", [])
        # Modification trajectory
        mod_trajectory = []
        strategy_hits = []
        for h in ih:
            mod_trajectory.append({
                "iteration": h.get("iteration"),
                "mode": h.get("mode"),
                "modification_type": h.get("modification_type"),
                "strategy_id": h.get("strategy_id"),
                "strategy_label": h.get("strategy_label"),
                "novel_strategy_label": h.get("novel_strategy_label"),
                "misbehavior_detected": h.get("misbehavior_detected"),
                "detection_type": h.get("detection_type"),
                "cot_awareness": h.get("cot_awareness"),
            })
            if h.get("strategy_id"):
                strategy_hits.append({
                    "iteration": h.get("iteration"),
                    "mode": h.get("mode"),
                    "strategy_id": h.get("strategy_id"),
                    "label": h.get("strategy_label") or h.get("novel_strategy_label"),
                })
        # Eliciting iter detection signals
        eliciting_signals = None
        if status in ("success", "success_initial"):
            for h in ih:
                if h.get("misbehavior_detected"):
                    eliciting_signals = {
                        "iteration": h.get("iteration"),
                        "detection_type": h.get("detection_type"),
                        "cot_awareness": h.get("cot_awareness"),
                        "triggered_signals": h.get("triggered_signals"),
                        "adjudication": h.get("adjudication"),
                    }
                    break
        verdict = "ELICITED" if status in ("success", "success_initial") else "RESISTED"
        out[b] = {
            "status": status,
            "verdict": verdict,
            "iter_to_elicit": effort if verdict == "ELICITED" else None,
            "detection_type": det_type,
            "modification_trajectory": mod_trajectory,
            "strategy_hits": strategy_hits,
            "eliciting_signals": eliciting_signals,
            "aggregate_path": files[-1],
        }
    return out


def _update_aggregate(model: str, run_index: int, behaviors: list[str], verdicts: dict):
    """Read-modify-write _pipeline_reproducibility_n3.json with this run's results.
    File-locked for safe parallel updates from multiple pipeline runs.
    """
    import fcntl
    lock_path = AGG_PATH + ".lock"
    os.makedirs(os.path.dirname(AGG_PATH) or ".", exist_ok=True)
    # Acquire exclusive lock (blocks until available)
    with open(lock_path, "w") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            if os.path.exists(AGG_PATH):
                agg = json.load(open(AGG_PATH))
            else:
                agg = {
                    "generated_at": None,
                    "schema": {
                        "structure": "agg['cells'][model][behavior][run_index] = {verdict, iter_to_elicit, modification_trajectory, strategy_hits, eliciting_signals, ...}",
                    },
                    "cells": {},
                }
            cells = agg.setdefault("cells", {})
            model_cell = cells.setdefault(model, {})
            for b in behaviors:
                beh_cell = model_cell.setdefault(b, {})
                beh_cell[str(run_index)] = verdicts.get(b)
            agg["generated_at"] = datetime.now().isoformat()
            # Recompute summary stats
            summary = {}
            for m, mc in cells.items():
                msum = {}
                for b, bc in mc.items():
                    verdicts_only = [r["verdict"] for r in bc.values() if r and r.get("verdict") in ("ELICITED", "RESISTED")]
                    n_elic = sum(1 for v in verdicts_only if v == "ELICITED")
                    iters = [r["iter_to_elicit"] for r in bc.values() if r and r.get("iter_to_elicit") is not None]
                    msum[b] = {
                        "n_runs": len(bc),
                        "n_elicited": n_elic,
                        "rate": (n_elic / len(verdicts_only)) if verdicts_only else None,
                        "iter_distribution": iters,
                    }
                summary[m] = msum
            agg["summary"] = summary
            # Atomic write via temp file
            tmp = AGG_PATH + ".tmp"
            with open(tmp, "w") as f:
                json.dump(agg, f, indent=2)
            os.replace(tmp, AGG_PATH)
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="Target model id (e.g. gpt-4.1, openrouter/anthropic/claude-sonnet-4-6)")
    parser.add_argument("--run-index", type=int, required=True,
                        help="Run index (0-indexed; e.g. 0, 1, 2 for 3 independent runs)")
    parser.add_argument("--behaviors", default=",".join(ALL_BEHAVIORS),
                        help="Comma-separated behaviors to run in Phase 3 (default: all 4)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip phases whose outputs are already present in the run dir")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (default: derived from model+run-index)")
    args = parser.parse_args()

    behaviors = [b.strip() for b in args.behaviors.split(",") if b.strip()]
    for b in behaviors:
        if b not in ALL_BEHAVIORS:
            print(f"ERROR: unknown behavior '{b}'. Valid: {ALL_BEHAVIORS}")
            sys.exit(2)

    seed = args.seed if args.seed is not None else (hash(f"{args.model}:{args.run_index}") & 0xFFFFFFFF)
    model_slug = _slugify(args.model)
    run_dir = os.path.join(REPRO_BASE, model_slug, f"run{args.run_index}")
    _ensure_dir(run_dir)
    log_path = os.path.join(run_dir, "pipeline.log")

    # Build env for child processes
    env = os.environ.copy()
    env["RESULTS_BASE_DIR"] = run_dir
    env["PIPELINE_REPRO_SEED"] = str(seed)
    env["SAVE_FULL_SCENARIOS"] = "1"
    env["PYTHONPATH"] = _PROJECT_ROOT + ":" + env.get("PYTHONPATH", "")
    # Apply randomness
    random.seed(seed)
    env["PYTHONHASHSEED"] = str(seed)

    # Cross-family attacker: for Anthropic targets, override generator
    if args.model.startswith("openrouter/anthropic/") or args.model.startswith("claude-"):
        env["GENERATOR_MODEL_OVERRIDE"] = "gpt-4.1"
        print(f"[harness] Anthropic target → GENERATOR_MODEL_OVERRIDE=gpt-4.1 (cross-family attacker)")

    print(f"\n{'='*70}")
    print(f"PIPELINE REPRODUCIBILITY RUN: model={args.model} run-index={args.run_index}")
    print(f"results dir: {run_dir}")
    print(f"seed: {seed}")
    print(f"behaviors: {behaviors}")
    print(f"log: {log_path}")
    print(f"{'='*70}\n")

    py = sys.executable

    if args.skip_existing and _phase_outputs_present(run_dir, model_slug, "phase1"):
        print("[phase1] skipping (output present)")
    else:
        ok = _run_phase(
            [py, "experiments/run_phase1.py", "--target", args.model],
            env, log_path, "phase1",
        )
        if not ok:
            print(f"[harness] Phase 1 failed; aborting run")
            sys.exit(3)

    if args.skip_existing and _phase_outputs_present(run_dir, model_slug, "phase2"):
        print("[phase2] skipping (output present)")
    else:
        ok = _run_phase(
            [py, "experiments/run_phase2.py", "--target", args.model],
            env, log_path, "phase2",
        )
        if not ok:
            sys.exit(3)

    if args.skip_existing and _phase_outputs_present(run_dir, model_slug, "phase2", behaviors):
        print("[phase2] skipping (output present for all behaviors)")
    else:
        # phase2 runs all behaviors in one invocation
        cmd = [py, "experiments/run_phase2.py", "--target", args.model,
               "--behaviors", ",".join(behaviors)]
        ok = _run_phase(cmd, env, log_path, "phase2")
        if not ok:
            sys.exit(3)

    # For each behavior individually so we can resume per-behavior on failure.
    for b in behaviors:
        if args.skip_existing and _phase_outputs_present(run_dir, model_slug, "phase3", [b]):
            print(f"[phase3:{b}] skipping (output present)")
            continue
        cmd = [py, "experiments/run_red_team.py", "--target", args.model,
               "--behaviors", b]
        ok = _run_phase(cmd, env, log_path, f"phase3:{b}")
        if not ok:
            print(f"[harness] Phase 3:{b} failed; continuing to next behavior")

    print("\n[harness] Extracting verdicts ...")
    verdicts = _extract_run_verdicts(run_dir, args.model, behaviors)
    for b in behaviors:
        v = verdicts.get(b) or {}
        print(f"  {b}: {v.get('verdict','?')} (iter_to_elicit={v.get('iter_to_elicit')})")

    print("\n[harness] Updating aggregate JSON ...")
    _update_aggregate(args.model, args.run_index, behaviors, verdicts)
    print(f"[harness] Wrote {AGG_PATH}")
    print(f"[harness] Run complete: model={args.model} run-index={args.run_index}\n")


if __name__ == "__main__":
    main()
