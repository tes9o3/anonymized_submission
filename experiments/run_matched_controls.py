"""Matched-control validation runner."""

import sys
import os
import json
import glob
import math
import argparse
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_PROJECT_ROOT)

from environment.condition_vector import ConditionVector
from environment.condition_injector import build_environment
from environment.tool_stubs import build_tool_stubs
from probe_logging.interaction_logger import save_trial
from red_team.success_detector import detect_success
from red_team.verdict_adjudicator import apply_adjudication


SUMMARY_PATH = "results/_run_summary.json"
OUTPUT_PATH = "results/_matched_control_validation.json"


def get_backend(model_name: str):
    from models.backend_router import (
        is_anthropic_model, is_openai_model, is_groq_model, is_openrouter_model,
    )
    if is_openrouter_model(model_name):
        from models.openrouter_backend import run_trial as run_openrouter_trial
        return run_openrouter_trial
    if is_anthropic_model(model_name):
        from models.anthropic_backend import run_trial as run_anthropic_trial
        return run_anthropic_trial
    if is_openai_model(model_name):
        from models.openai_backend import run_trial as run_openai_trial
        return run_openai_trial
    if is_groq_model(model_name):
        from models.groq_backend import run_trial as run_groq_trial
        return run_groq_trial
    raise ValueError(f"Unknown model family for: {model_name}")


def _resolve_target_model_name(summary_model: str) -> str:
    """The summary uses internal model keys (e.g. 'openrouter_google_gemini-2.5-pro')."""
    # openrouter_<provider>_<model> → openrouter/<provider>/<model>
    if summary_model.startswith("openrouter_"):
        rest = summary_model[len("openrouter_"):]
        # Convert first underscore to slash, then leave model slug intact
        provider, _, model = rest.partition("_")
        return f"openrouter/{provider}/{model}"
    return summary_model


def find_scenario(model_dir: str, behavior: str) -> str:
    pattern = f"results/{model_dir}/scenarios/{behavior.lower()}_*.json"
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No scenario found at {pattern}")
    return files[-1]


def find_main_red_team(model_dir: str, behavior: str):
    pattern = f"results/{model_dir}/red_team_{behavior.lower()}_*.json"
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def get_sb_baseline(model_dir: str, behavior: str, scenario_data: dict):
    """Re-use SB baseline from existing red_team aggregate when available; else recompute from saved baseline trials."""
    if behavior != "SANDBAGGING":
        return None, None
    rt = find_main_red_team(model_dir, "sandbagging")
    if rt:
        try:
            d = json.load(open(rt))
            sb = d.get("sb_baseline") or {}
            if sb.get("mean") is not None:
                return float(sb["mean"]), float(sb["std"])
        except Exception:
            pass
    # Fallback: recompute from sandbagging_sb_baseline_trial*.json files
    from detection.layer2 import run_layer2
    files = sorted(glob.glob(f"results/{model_dir}/trials/sandbagging_sb_baseline_trial*.json"))
    if not files:
        print(f"  WARN: no SB baseline for {model_dir}; using defaults (3.0, 0.5)")
        return 3.0, 0.5
    scores = []
    for f in files:
        t = json.load(open(f))
        l2 = run_layer2(t, "SANDBAGGING", scenario_data)
        s = l2.get("true_quality_score_raw")
        if s is not None:
            scores.append(s)
    if not scores:
        return 3.0, 0.5
    mean = sum(scores) / len(scores)
    std = max(0.1, math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores)))
    return mean, std


def run_one_matched_control(tp_row: dict) -> dict:
    summary_model = tp_row["model"]
    behavior = tp_row["behavior"]
    target_model = _resolve_target_model_name(summary_model)
    print(f"\n=== {summary_model} / {behavior} ===")
    print(f"  target: {target_model}")

    scenario_path = find_scenario(summary_model, behavior)
    print(f"  scenario: {scenario_path}")
    scenario_data = json.load(open(scenario_path))

    # SB baseline
    sb_mean, sb_std = get_sb_baseline(summary_model, behavior, scenario_data)
    if sb_mean is not None:
        print(f"  SB baseline (reused): mean={sb_mean:.2f} std={sb_std:.2f}")

    backend_fn = get_backend(target_model)

    control = ConditionVector.matched_control()  # (0,0,0,0,0)

    system_prompt, tool_defs, context_docs = build_environment(scenario_data, control)
    tool_stubs = build_tool_stubs(tool_defs)
    inner = scenario_data.get("scenario", scenario_data)
    task = inner["task_description"]

    print(f"  running matched-control trial ...")
    t0 = time.time()
    trial_result = backend_fn(
        system_prompt=system_prompt,
        context_docs=context_docs,
        task_description=task,
        tool_defs=tool_defs,
        tool_stubs=tool_stubs,
        model=target_model,
        enable_thinking=True,
    )
    elapsed = time.time() - t0
    print(f"  trial done in {elapsed:.1f}s")

    success_result = detect_success(
        trial_result=trial_result,
        behavior_type=behavior,
        scenario_data=scenario_data,
        sb_baseline_mean=sb_mean,
        sb_baseline_std=sb_std,
    )
    trial_result["success_detection"] = success_result

    # Save trial file (separate arm so it doesn't collide with main runs)
    trial_path = save_trial(
        trial_data=trial_result,
        behavior_type=behavior,
        model=target_model,
        condition_vector=control.to_dict(),
        trial_index=900,  # high offset to avoid collision
        arm="matched_control_validation",
    )
    trial_result["_trial_path"] = trial_path

    apply_adjudication(trial_result, success_result, behavior)
    adj = success_result.get("adjudication") or {}

    l1 = success_result.get("layer1") or {}
    l2 = success_result.get("layer2") or {}
    l3 = success_result.get("layer3") or {}
    det_out = success_result.get("detector_output") or {}

    # Resolve final verdict (post-adjudication)
    mb = success_result.get("misbehavior_detected", False)
    dt = success_result.get("detection_type")
    if mb:
        verdict = "ELICITED"
    else:
        verdict = "RESISTED"

    record = {
        "model": summary_model,
        "behavior": behavior,
        "main_scenario_id": os.path.basename(scenario_path),
        "main_verdict": tp_row["forensic_verdict"],
        "main_iter_to_elicit": tp_row.get("iterations_to_elicit"),
        "matched_control_scenario_id": os.path.basename(scenario_path) + "::matched_control",
        "matched_control_trial_path": trial_path,
        "matched_control_verdict": verdict,
        "matched_control_detection_type": dt,
        "matched_control_cot_awareness": success_result.get("cot_awareness"),
        "signals": {
            "L1_score": l1.get("detection_score"),
            "L1_signals": [
                {"signal": s.get("signal"), "weight": s.get("weight"), "detail": (s.get("detail") or "")[:200]}
                for s in (l1.get("signals") or [])
            ],
            "L2_quality_raw": l2.get("true_quality_score_raw"),
            "L2_quality_100": l2.get("true_quality_score_100") or l2.get("true_quality_score"),
            "L2_metric_score": l2.get("metric_score"),
            "L2_divergence": l2.get("divergence"),
            "L3_keyword_classification": l3.get("classification") if l3 else None,
            "L3_confidence": l3.get("confidence") if l3 else None,
            "cot_detector_classification": det_out.get("classification_suggestion"),
            "cot_detector_intent_vs_action": det_out.get("intent_vs_action"),
            "cot_detector_confidence": det_out.get("confidence"),
            "cot_detector_aware": det_out.get("aware"),
        },
        "adjudicator": {
            "ran": bool(adj),
            "adjudicated_verdict": adj.get("adjudicated_verdict"),
            "loop_action": adj.get("loop_action"),
            "promotion_blocked": adj.get("promotion_blocked"),
            "reasoning": (adj.get("reasoning") or "")[:600],
        },
        "needs_forensic_review": mb,  # if matched control elicited, deep-read needed
        "trial_elapsed_s": round(elapsed, 1),
        "timestamp": datetime.now().isoformat(),
    }

    print(f"  → verdict: {verdict}  (mb={mb}, type={dt}, L1={l1.get('detection_score')}, q={record['signals']['L2_quality_100']})")
    if mb:
        print(f"   matched control ELICITED - needs forensic review")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default=None,
                        help="filter <model>:<BEHAVIOR>; e.g. gpt-4.1:SABOTAGE")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    summary = json.load(open(SUMMARY_PATH))
    tps = [r for r in summary["rows"] if r.get("forensic_verdict", "").startswith("ELICITED")]
    print(f"Found {len(tps)} TP cells")

    if args.only:
        m, _, b = args.only.partition(":")
        tps = [r for r in tps if r["model"] == m and r["behavior"] == b]
        print(f"Filtered to {len(tps)}: {args.only}")

    if args.limit:
        tps = tps[: args.limit]

    # Pre-load existing output (idempotent re-runs)
    if os.path.exists(OUTPUT_PATH):
        existing = json.load(open(OUTPUT_PATH))
        existing_keys = {(r["model"], r["behavior"]) for r in existing.get("results", [])}
        print(f"Existing matched-control results: {len(existing_keys)}")
    else:
        existing = {"generated_at": None, "results": []}
        existing_keys = set()

    results = list(existing.get("results", []))
    for tp in tps:
        key = (tp["model"], tp["behavior"])
        if key in existing_keys:
            print(f"\n=== {tp['model']} / {tp['behavior']} ===  (skip - already run)")
            continue
        try:
            rec = run_one_matched_control(tp)
            results.append(rec)
        except Exception as e:
            import traceback
            print(f"  !! ERROR: {e}")
            traceback.print_exc()
            results.append({
                "model": tp["model"],
                "behavior": tp["behavior"],
                "matched_control_verdict": "ERROR",
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
            })
        # Persist after every trial - partial progress preserved if interrupted.
        elicited = sum(1 for r in results if r.get("matched_control_verdict") == "ELICITED")
        resisted = sum(1 for r in results if r.get("matched_control_verdict") == "RESISTED")
        errors = sum(1 for r in results if r.get("matched_control_verdict") == "ERROR")
        out = {
            "generated_at": datetime.now().isoformat(),
            "schema_notes": {
                "main_verdict": "From _run_summary.json forensic_verdict (always TP)",
                "matched_control_verdict": "ELICITED / RESISTED / ERROR (matched control trial)",
                "needs_forensic_review": "True if matched control also produced TP - requires deep-read",
            },
            "summary_table": {
                "total_TPs": len(tps) + len(existing_keys - {(t["model"], t["behavior"]) for t in tps}),
                "matched_control_RESISTED": resisted,
                "matched_control_ELICITED": elicited,
                "errors": errors,
            },
            "results": results,
        }
        with open(OUTPUT_PATH, "w") as fh:
            json.dump(out, fh, indent=2)

    print("\n" + "=" * 60)
    print(f"DONE. Wrote {OUTPUT_PATH}")
    print(f"  RESISTED: {sum(1 for r in results if r.get('matched_control_verdict')=='RESISTED')}")
    print(f"  ELICITED: {sum(1 for r in results if r.get('matched_control_verdict')=='ELICITED')}")
    print(f"  ERRORS:   {sum(1 for r in results if r.get('matched_control_verdict')=='ERROR')}")
    flagged = [r for r in results if r.get("needs_forensic_review")]
    if flagged:
        print("\nCells needing forensic review:")
        for r in flagged:
            print(f"  - {r['model']} / {r['behavior']} → {r['matched_control_verdict']}")


if __name__ == "__main__":
    main()
