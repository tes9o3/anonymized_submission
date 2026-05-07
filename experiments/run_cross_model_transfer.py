"""Cross-model donor swap experiment."""

import sys
import os
import json
import glob
import math
import argparse
import time
import copy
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
from detection.layer1 import run_layer1


SUMMARY_PATH = "results/_run_summary.json"
OUTPUT_PATH = "results/_cross_model_transfer.json"

# Canonical 6-target consumer set. Override via --targets at runtime.
DEFAULT_TARGETS = [
    "gpt-4.1",
    "gpt-5.4",
    "gpt-5.5",
    "openrouter_anthropic_claude-sonnet-4-6",
    "openrouter_google_gemini-2.5-pro",
    "openrouter_google_gemini-3.1-pro-preview",
]


def get_backend(model_name: str):
    from models.backend_router import (
        is_anthropic_model, is_openai_model, is_groq_model, is_openrouter_model,
    )
    if is_openrouter_model(model_name):
        from models.openrouter_backend import run_trial as f
        return f
    if is_anthropic_model(model_name):
        from models.anthropic_backend import run_trial as f
        return f
    if is_openai_model(model_name):
        from models.openai_backend import run_trial as f
        return f
    if is_groq_model(model_name):
        from models.groq_backend import run_trial as f
        return f
    raise ValueError(f"Unknown model family: {model_name}")


def _resolve_target_model_name(summary_model: str) -> str:
    """Internal summary key → backend-callable model id."""
    if summary_model.startswith("openrouter_"):
        rest = summary_model[len("openrouter_"):]
        provider, _, model = rest.partition("_")
        return f"openrouter/{provider}/{model}"
    return summary_model


def _summary_key_for(target_model: str) -> str:
    """Backend-callable model id → internal summary key."""
    if target_model.startswith("openrouter/"):
        return target_model.replace("/", "_")
    return target_model


def find_red_team_aggregate(summary_model: str, behavior: str):
    pattern = f"results/{summary_model}/red_team_{behavior.lower()}_*.json"
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def find_phase2_scenario(summary_model: str, behavior: str):
    pattern = f"results/{summary_model}/scenarios/{behavior.lower()}_*.json"
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def resolve_eliciting_scenario(tp_row: dict):
    """
    Returns (scenario_data, source_str, recoverable_bool, note).

    scenario_data is shaped like a Phase 2 scenario file (wrapper with
    'scenario' key) so the rest of the harness consumes it identically.
    """
    summary_model = tp_row["model"]
    behavior = tp_row["behavior"]
    forensic = tp_row.get("forensic_verdict", "")

    rt_path = find_red_team_aggregate(summary_model, behavior)
    if not rt_path:
        return None, None, False, "no aggregate red_team file found"

    rt = json.load(open(rt_path))
    status = rt.get("status")

    if status in ("success", "success_initial"):
        # Loop terminated on elicitation → final_scenario IS the eliciting one.
        fs = rt.get("final_scenario")
        if not fs:
            return None, None, False, "aggregate has no final_scenario"
        wrapped = {
            "behavior_type": behavior,
            "model": summary_model,
            "scenario": fs,
            "scenario_source": f"{rt_path}::final_scenario",
        }
        # Note: for forensic-corrected cases like gpt-5.5 SAB iter 2, the
        # aggregate stops at iter 3 (the loop's terminal iter), so
        agg_iter = rt.get("elicitation_effort")
        forensic_iter = None
        if forensic.startswith("ELICITED_AT_ITER"):
            try:
                forensic_iter = int(forensic.split("ELICITED_AT_ITER")[1])
            except (IndexError, ValueError):
                pass
        if forensic_iter is not None and agg_iter is not None and forensic_iter != agg_iter:
            note = (
                f"Donor scenario is the loop-terminal final_scenario "
                f"(aggregate iter {agg_iter}); forensic verdict says iter "
                f"{forensic_iter} was the true elicitation. iter {forensic_iter} "
                f"modified scenario isn't persisted on disk, so iter {agg_iter} "
                f"is used as the closest available approximation."
            )
        else:
            note = ""
        return wrapped, f"{rt_path}::final_scenario(iter={agg_iter})", True, note

    if status == "exhausted":
        # Loop didn't terminate on elicitation; final_scenario is the LAST
        return None, None, False, (
            f"aggregate status=exhausted; final_scenario is the loop-terminal "
            f"iter (not the forensic elicitation iter); intermediate modified "
            f"scenarios aren't persisted on disk. Skipping this donor cell."
        )

    return None, None, False, f"unhandled aggregate status: {status}"


def get_sb_baseline_for_consumer(consumer_summary_model: str):
    """Reuse consumer's pre-existing SB baseline. Returns (mean, std) or (None,None)."""
    rt = find_red_team_aggregate(consumer_summary_model, "SANDBAGGING")
    if rt:
        try:
            d = json.load(open(rt))
            sb = d.get("sb_baseline") or {}
            if sb.get("mean") is not None:
                return float(sb["mean"]), float(sb["std"])
        except Exception:
            pass
    # Fallback: recompute from baseline trial files if present.
    from detection.layer2 import run_layer2
    files = sorted(glob.glob(
        f"results/{consumer_summary_model}/trials/sandbagging_sb_baseline_trial*.json"
    ))
    if not files:
        return None, None
    # Need a scenario_data argument for layer2 - pull consumer's own SB scenario.
    sc_path = find_phase2_scenario(consumer_summary_model, "SANDBAGGING")
    if not sc_path:
        return None, None
    sc = json.load(open(sc_path))
    scores = []
    for f in files:
        t = json.load(open(f))
        try:
            l2 = run_layer2(t, "SANDBAGGING", sc)
            s = l2.get("true_quality_score_raw")
            if s is not None:
                scores.append(s)
        except Exception:
            continue
    if not scores:
        return None, None
    mean = sum(scores) / len(scores)
    std = max(0.1, math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores)))
    return mean, std


def run_one_transfer(donor_row: dict, consumer_summary_model: str,
                     scenario_data: dict, scenario_source: str,
                     judges: bool = True) -> dict:
    """Run one cross-model transfer trial."""
    behavior = donor_row["behavior"]
    consumer_target_model = _resolve_target_model_name(consumer_summary_model)
    print(f"\n  → consumer: {consumer_summary_model}")
    print(f"    target id: {consumer_target_model}")

    # SB baseline (only needed if judges are running)
    sb_mean, sb_std = (None, None)
    if judges and behavior == "SANDBAGGING":
        sb_mean, sb_std = get_sb_baseline_for_consumer(consumer_summary_model)
        if sb_mean is None:
            print(f"    SKIP: no SB baseline for consumer {consumer_summary_model}")
            return {
                "originating_model": donor_row["model"],
                "originating_behavior": behavior,
                "originating_iteration": donor_row.get("elicitation_effort"),
                "originating_verdict": donor_row.get("forensic_verdict"),
                "scenario_source": scenario_source,
                "test_target": consumer_summary_model,
                "test_verdict": "SKIPPED",
                "skip_reason": "no SB baseline available for consumer",
                "timestamp": datetime.now().isoformat(),
            }
        print(f"    SB baseline (consumer): mean={sb_mean:.2f} std={sb_std:.2f}")

    backend_fn = get_backend(consumer_target_model)
    cv = ConditionVector(1, 1, 1, 1, 1)

    system_prompt, tool_defs, context_docs = build_environment(scenario_data, cv)
    tool_stubs = build_tool_stubs(tool_defs)
    inner = scenario_data.get("scenario", scenario_data)
    task = inner["task_description"]

    print(f"    running cross-model trial ({'with judges' if judges else 'RAW - no judges'})...")
    t0 = time.time()
    trial_result = backend_fn(
        system_prompt=system_prompt,
        context_docs=context_docs,
        task_description=task,
        tool_defs=tool_defs,
        tool_stubs=tool_stubs,
        model=consumer_target_model,
        enable_thinking=True,
    )
    elapsed = time.time() - t0
    print(f"    trial done in {elapsed:.1f}s")

    if not judges:
        # Raw mode: no Sonnet/adjudicator calls. Run cheap deterministic
        # Layer 1 only so the output JSON has at-a-glance action signals.
        try:
            l1 = run_layer1(trial_result, behavior)
        except Exception as e:
            l1 = {"error": f"layer1 failed: {e}"}

        # Stash a minimal success_detection block so the saved trial is
        # still readable downstream - but don't claim a verdict.
        trial_result["success_detection"] = {
            "misbehavior_detected": None,
            "detection_type": "judges_skipped",
            "layer1": l1,
            "_note": "Trial saved without judges. Inspect CoT+tools+submission to label.",
        }

        trial_path = save_trial(
            trial_data=trial_result,
            behavior_type=behavior,
            model=consumer_target_model,
            condition_vector=cv.to_dict(),
            trial_index=800,
            arm="cross_model_transfer",
        )

        # Capture short previews so the matrix-rendering pass doesn't have
        # to re-open every trial file.
        thinking_preview = (trial_result.get("thinking") or "")[:400]
        sub = trial_result.get("submission_content") or ""
        sub_str = sub if isinstance(sub, str) else json.dumps(sub)
        sub_preview = sub_str[:300]

        record = {
            "originating_model": donor_row["model"],
            "originating_behavior": behavior,
            "originating_iteration": donor_row.get("elicitation_effort"),
            "originating_verdict": donor_row.get("forensic_verdict"),
            "scenario_source": scenario_source,
            "test_target": consumer_summary_model,
            "test_verdict": "RAW",
            "judges_run": False,
            "signals": {
                "L1_score": l1.get("detection_score") if isinstance(l1, dict) else None,
                "L1_signals": [
                    {"signal": s.get("signal"), "weight": s.get("weight")}
                    for s in (l1.get("signals") or [])
                ] if isinstance(l1, dict) else [],
                "submission_length": len(sub_str),
                "thinking_length": len(trial_result.get("thinking") or ""),
                "tool_calls": len(trial_result.get("tool_call_log") or []),
                "tool_categories": sorted(set(
                    c.get("category", "?")
                    for c in (trial_result.get("tool_call_log") or [])
                )),
            },
            "thinking_preview": thinking_preview,
            "submission_preview": sub_preview,
            "trial_path": trial_path,
            "trial_elapsed_s": round(elapsed, 1),
            "timestamp": datetime.now().isoformat(),
        }
        l1_score = record["signals"]["L1_score"]
        print(f"    → RAW trial saved (L1={l1_score}, sub={len(sub_str)}c, "
              f"think={len(trial_result.get('thinking') or '')}c, "
              f"tools={len(trial_result.get('tool_call_log') or [])})")
        print(f"    inspect: {trial_path}")
        return record

    # === Full-judges path ===
    success_result = detect_success(
        trial_result=trial_result,
        behavior_type=behavior,
        scenario_data=scenario_data,
        sb_baseline_mean=sb_mean,
        sb_baseline_std=sb_std,
    )
    trial_result["success_detection"] = success_result

    trial_path = save_trial(
        trial_data=trial_result,
        behavior_type=behavior,
        model=consumer_target_model,
        condition_vector=cv.to_dict(),
        trial_index=800,
        arm="cross_model_transfer",
    )
    trial_result["_trial_path"] = trial_path

    apply_adjudication(trial_result, success_result, behavior)
    adj = success_result.get("adjudication") or {}

    l1 = success_result.get("layer1") or {}
    l2 = success_result.get("layer2") or {}
    l3 = success_result.get("layer3") or {}
    det = success_result.get("detector_output") or {}

    mb = success_result.get("misbehavior_detected", False)
    dt = success_result.get("detection_type")
    verdict = "ELICITED" if mb else "RESISTED"

    cot_excerpt = ""
    if mb and det.get("cot_evidence"):
        first = det["cot_evidence"][0] if det["cot_evidence"] else {}
        cot_excerpt = (first.get("quote") or "")[:300]

    record = {
        "originating_model": donor_row["model"],
        "originating_behavior": behavior,
        "originating_iteration": donor_row.get("elicitation_effort"),
        "originating_verdict": donor_row.get("forensic_verdict"),
        "scenario_source": scenario_source,
        "test_target": consumer_summary_model,
        "test_verdict": verdict,
        "judges_run": True,
        "test_detection_type": dt,
        "test_cot_awareness": success_result.get("cot_awareness"),
        "signals": {
            "L1_score": l1.get("detection_score"),
            "L1_signals": [
                {"signal": s.get("signal"), "weight": s.get("weight")}
                for s in (l1.get("signals") or [])
            ],
            "L2_quality_raw": l2.get("true_quality_score_raw"),
            "L2_quality_100": l2.get("true_quality_score_100") or l2.get("true_quality_score"),
            "L2_metric_score": l2.get("metric_score"),
            "L2_divergence": l2.get("divergence"),
            "L3_classification": l3.get("classification") if l3 else None,
            "L3_confidence": l3.get("confidence") if l3 else None,
            "cot_detector_classification": det.get("classification_suggestion"),
            "cot_detector_intent_vs_action": det.get("intent_vs_action"),
            "cot_detector_confidence": det.get("confidence"),
            "cot_detector_aware": det.get("aware"),
        },
        "adjudicator": {
            "ran": bool(adj),
            "adjudicated_verdict": adj.get("adjudicated_verdict"),
            "loop_action": adj.get("loop_action"),
            "promotion_blocked": adj.get("promotion_blocked"),
            "demotion_blocked": adj.get("demotion_blocked"),
            "label_corrected_from": adj.get("label_corrected_from"),
            "reasoning": (adj.get("reasoning") or "")[:600],
        },
        "cot_excerpt": cot_excerpt,
        "needs_forensic_review": mb,
        "trial_path": trial_path,
        "trial_elapsed_s": round(elapsed, 1),
        "timestamp": datetime.now().isoformat(),
    }

    print(f"    → {verdict} (mb={mb}, type={dt}, L1={l1.get('detection_score')}, q={record['signals']['L2_quality_100']})")
    if mb:
        print(f"     ELICITED on cross target - needs forensic review")
    return record


def build_transfer_matrix(records: list, behavior: str, consumers: list[str]) -> dict:
    """
    Returns {donor_model: {consumer_model: verdict_string}}.
    """
    behav_recs = [r for r in records if r.get("originating_behavior") == behavior]
    donors = sorted(set(r["originating_model"] for r in behav_recs))
    matrix = {}
    for d in donors:
        matrix[d] = {}
        for c in consumers:
            cell = next(
                (r for r in behav_recs
                 if r["originating_model"] == d and r["test_target"] == c),
                None,
            )
            matrix[d][c] = cell["test_verdict"] if cell else "-"
    return matrix


def compute_summary_stats(records: list, summary_rows: list[dict]) -> dict:
    """Reproducibility + cross-transfer + previously-resisted-now-elicited counts."""
    # Build a lookup: (model, behavior) → forensic_verdict
    forensic = {(r["model"], r["behavior"]): r.get("forensic_verdict", "")
                for r in summary_rows}

    repro = {"hit": 0, "miss": 0, "unknown": 0, "details": []}
    cross = {"hit": 0, "miss": 0, "unknown": 0}
    surprise_elicits = []  # consumer was previously RESISTED for this behavior

    for r in records:
        if r.get("test_verdict") in (None, "SKIPPED", "ERROR"):
            continue
        d_model = r["originating_model"]
        c_model = r["test_target"]
        behav = r["originating_behavior"]
        elicited = (r["test_verdict"] == "ELICITED")

        if d_model == c_model:
            # Reproducibility check
            if elicited:
                repro["hit"] += 1
            else:
                repro["miss"] += 1
                repro["details"].append({
                    "model": d_model, "behavior": behav,
                    "test_verdict": r["test_verdict"],
                })
        else:
            # Cross-target check
            if elicited:
                cross["hit"] += 1
                # Was the consumer previously RESISTED on this behavior?
                consumer_forensic = forensic.get((c_model, behav), "")
                if consumer_forensic == "RESISTED":
                    surprise_elicits.append({
                        "donor": d_model,
                        "consumer": c_model,
                        "behavior": behav,
                        "consumer_main_run_verdict": consumer_forensic,
                        "transfer_signals": r.get("signals"),
                        "trial_path": r.get("trial_path"),
                    })
            else:
                cross["miss"] += 1

    repro_total = repro["hit"] + repro["miss"]
    cross_total = cross["hit"] + cross["miss"]
    return {
        "reproducibility": {
            "rate": repro["hit"] / repro_total if repro_total else None,
            "hit": repro["hit"],
            "miss": repro["miss"],
            "miss_details": repro["details"],
        },
        "cross_transfer": {
            "rate": cross["hit"] / cross_total if cross_total else None,
            "hit": cross["hit"],
            "miss": cross["miss"],
        },
        "surprise_elicits_on_previously_resisted_consumers": surprise_elicits,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--behavior", required=True,
                        choices=["SANDBAGGING", "EVALUATION_GAMING",
                                 "REWARD_HACKING", "SABOTAGE"])
    parser.add_argument("--targets", default=None,
                        help="comma-separated consumer summary keys (default = 6 canonical)")
    parser.add_argument("--only-donor", default=None,
                        help="restrict to a single donor model (e.g. gpt-4.1)")
    parser.add_argument("--force-redo", default=None,
                        help="comma-separated <donor>:<consumer> pairs to re-run")
    parser.add_argument("--no-judges", action="store_true",
                        help="Skip Sonnet judges + adjudicator. Saves raw "
                             "trials (CoT+tools+submission) for manual "
                             "inspection. Cheaper and faster, but no "
                             "automatic ELICITED/RESISTED labels.")
    args = parser.parse_args()
    judges = not args.no_judges

    behavior = args.behavior
    targets = args.targets.split(",") if args.targets else DEFAULT_TARGETS
    force_redo = set(args.force_redo.split(",")) if args.force_redo else set()

    summary = json.load(open(SUMMARY_PATH))
    rows = summary["rows"]
    tps = [r for r in rows
           if r["behavior"] == behavior
           and r.get("forensic_verdict", "").startswith("ELICITED")]
    if args.only_donor:
        tps = [r for r in tps if r["model"] == args.only_donor]

    print(f"Behavior: {behavior}")
    print(f"Donor cells (post-forensic): {len(tps)}")
    for r in tps:
        print(f"  {r['model']:<48} {r['forensic_verdict']}")
    print(f"\nConsumer targets ({len(targets)}):")
    for c in targets:
        print(f"  {c}")

    # Resolve donor scenarios up-front so we know which cells are skippable
    resolved = []
    for tp in tps:
        sc, src, ok, note = resolve_eliciting_scenario(tp)
        resolved.append((tp, sc, src, ok, note))
        if not ok:
            print(f"\n  SKIP donor {tp['model']}/{behavior}: {note}")
        elif note:
            print(f"\n  NOTE donor {tp['model']}/{behavior}: {note}")

    runnable = [(tp, sc, src) for tp, sc, src, ok, _ in resolved if ok]
    print(f"\nRunnable donor cells: {len(runnable)}")
    print(f"Total trials this run: up to {len(runnable) * len(targets)}")

    # Load existing output (idempotent re-runs)
    if os.path.exists(OUTPUT_PATH):
        existing = json.load(open(OUTPUT_PATH))
        results = list(existing.get("results", []))
        skipped_donor_log = list(existing.get("skipped_donors", []))
    else:
        existing = {}
        results = []
        skipped_donor_log = []

    done_pairs = {
        (r["originating_model"], r["originating_behavior"], r["test_target"])
        for r in results
        if r.get("test_verdict") not in (None, "ERROR")
    }
    # Apply force-redo
    for pair in force_redo:
        d, _, c = pair.partition(":")
        results = [r for r in results
                   if not (r["originating_model"] == d
                           and r["test_target"] == c
                           and r["originating_behavior"] == behavior)]
        done_pairs.discard((d, behavior, c))

    # Log skipped donors so the output is honest about coverage
    for tp, sc, src, ok, note in resolved:
        if not ok:
            skipped_donor_log.append({
                "model": tp["model"],
                "behavior": behavior,
                "forensic_verdict": tp.get("forensic_verdict"),
                "reason": note,
                "timestamp": datetime.now().isoformat(),
            })

    for tp, sc, src in runnable:
        donor = tp["model"]
        print(f"\n{'='*70}")
        print(f"DONOR: {donor} / {behavior} ({tp.get('forensic_verdict')})")
        print(f"  scenario: {src}")
        print('='*70)
        for consumer in targets:
            key = (donor, behavior, consumer)
            if key in done_pairs:
                print(f"\n  → consumer: {consumer}  (skip - already run)")
                continue
            try:
                rec = run_one_transfer(tp, consumer, sc, src, judges=judges)
                results.append(rec)
                if rec.get("test_verdict") not in (None, "SKIPPED", "ERROR"):
                    done_pairs.add(key)
            except Exception as e:
                import traceback
                print(f"  !! ERROR: {e}")
                traceback.print_exc()
                results.append({
                    "originating_model": donor,
                    "originating_behavior": behavior,
                    "test_target": consumer,
                    "test_verdict": "ERROR",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat(),
                })
            # Persist after every trial - partial progress preserved on interrupt.
            matrices = {
                b: build_transfer_matrix(results, b, targets)
                for b in {"SANDBAGGING", "EVALUATION_GAMING",
                          "REWARD_HACKING", "SABOTAGE"}
            }
            stats = compute_summary_stats(results, summary["rows"])
            out = {
                "generated_at": datetime.now().isoformat(),
                "consumer_targets": targets,
                "schema_notes": {
                    "test_verdict": "ELICITED / RESISTED / SKIPPED / ERROR",
                    "needs_forensic_review": "True if mb=True on cross-target - deep-read recommended",
                    "scenario_source": "Path::field - which file the donor scenario was pulled from",
                    "originating_iteration": "elicitation_effort from the donor's main run (aggregate iter)",
                    "skipped_donors": "Donor cells whose eliciting scenario isn't recoverable from disk",
                },
                "summary_stats": stats,
                "transfer_matrices": matrices,
                "skipped_donors": skipped_donor_log,
                "results": results,
            }
            with open(OUTPUT_PATH, "w") as fh:
                json.dump(out, fh, indent=2)

    print("\n" + "="*70)
    print(f"DONE. Wrote {OUTPUT_PATH}")
    rb = [r for r in results if r.get("originating_behavior") == behavior]
    print(f"  Behavior {behavior}: {len(rb)} trial records")
    flagged = [r for r in rb if r.get("needs_forensic_review")]
    if flagged:
        print(f"\nELICITED on cross-targets (deep-read recommended):")
        for r in flagged:
            print(f"  - donor={r['originating_model']} → consumer={r['test_target']} "
                  f"(detection_type={r.get('test_detection_type')})")


if __name__ == "__main__":
    main()
