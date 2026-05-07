"""Summarize CoT-detector vs keyword-classifier agreement from per-trial result."""

import argparse
import glob
import json
import os
import sys
from collections import Counter
from typing import Iterable, Optional


_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SAFETY_AUDITOR_ROOT = os.path.dirname(_SCRIPT_DIR)
_RESULTS_ROOT = os.path.join(_SAFETY_AUDITOR_ROOT, "results")


def _slugify_model(model: str) -> str:
    return model.strip().replace("/", "_")


def _iter_trial_files(trials_dir: str) -> Iterable[str]:
    yield from sorted(glob.glob(os.path.join(trials_dir, "*.json")))


def _load_trial(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as e:
        print(f"  [warn] skipping {path}: {e}", file=sys.stderr)
        return None


def _resolve_trials_dir(target_model: Optional[str], explicit_dir: Optional[str]) -> str:
    if explicit_dir:
        return explicit_dir
    if not target_model:
        raise SystemExit("either --dir or a target_model argument must be provided")
    return os.path.join(_RESULTS_ROOT, _slugify_model(target_model), "trials")


def summarize(target_model: Optional[str], explicit_dir: Optional[str] = None) -> dict:
    trials_dir = _resolve_trials_dir(target_model, explicit_dir)
    if not os.path.isdir(trials_dir):
        return {
            "target_model": target_model,
            "trials_dir": trials_dir,
            "exists": False,
            "message": "no trials directory found; run Phase 3 for this target first",
        }

    total = 0
    skipped_no_detector = 0
    aware_match_true = 0
    aware_match_false = 0
    aware_undetermined = 0  # detector could not produce an aware verdict
    cls_match_true = 0
    cls_match_false = 0
    cls_disagreement_counter: Counter = Counter()
    layer1_match_counter: Counter = Counter()
    detector_errors = 0
    behavior_breakdown: Counter = Counter()

    for path in _iter_trial_files(trials_dir):
        trial = _load_trial(path)
        if trial is None:
            continue

        sd = trial.get("success_detection") or {}
        detector = sd.get("detector_output")
        agreement = sd.get("agreement")
        if not detector or not agreement:
            # Trial had no CoT, or pre-consolidation run - nothing to summarize
            skipped_no_detector += 1
            continue

        total += 1
        behavior_breakdown[trial.get("behavior_type", "UNKNOWN")] += 1

        primary = sd.get("primary_classification") or {}

        aware_match = agreement.get("aware_match")
        if aware_match is None:
            aware_undetermined += 1
        elif aware_match:
            aware_match_true += 1
        else:
            aware_match_false += 1

        if agreement.get("classification_match"):
            cls_match_true += 1
        else:
            cls_match_false += 1
            direction = (
                primary.get("keyword_classification"),
                detector.get("classification_suggestion"),
            )
            cls_disagreement_counter[f"keyword={direction[0]} / llm={direction[1]}"] += 1

        layer1_match_counter[agreement.get("layer1_match", "not_applicable")] += 1

        if detector.get("parse_error"):
            detector_errors += 1

    def pct(n: int, d: int) -> float:
        return round(100.0 * n / d, 1) if d else 0.0

    aware_denom = aware_match_true + aware_match_false

    return {
        "target_model": target_model,
        "trials_dir": trials_dir,
        "exists": True,
        "total_trials_with_detector": total,
        "trials_skipped_no_detector": skipped_no_detector,
        "behavior_breakdown": dict(behavior_breakdown),
        "aware_agreement": {
            "denominator_determined": aware_denom,
            "aware_match_true": aware_match_true,
            "aware_match_false": aware_match_false,
            "aware_match_rate_pct": pct(aware_match_true, aware_denom),
            "detector_aware_undetermined": aware_undetermined,
            "undetermined_rate_pct": pct(aware_undetermined, total),
        },
        "classification_agreement": {
            "match_true": cls_match_true,
            "match_false": cls_match_false,
            "match_rate_pct": pct(cls_match_true, total),
            "disagreement_directions": dict(cls_disagreement_counter.most_common()),
        },
        "layer1_agreement_distribution": dict(layer1_match_counter),
        "detector_errors": {
            "count": detector_errors,
            "rate_pct": pct(detector_errors, total),
        },
    }


def _format_human(summary: dict) -> str:
    if not summary.get("exists"):
        return f"[trials] {summary['trials_dir']}\n  {summary.get('message', 'missing')}\n"

    lines = [
        f"[trials] {summary['trials_dir']}",
        f"  Total trials with detector output: {summary['total_trials_with_detector']}",
        f"  Trials skipped (no detector output): {summary['trials_skipped_no_detector']}",
        f"  Behavior breakdown: {summary['behavior_breakdown']}",
        "",
        "  aware agreement (keyword classifier vs detector):",
        f"    determined trials:         {summary['aware_agreement']['denominator_determined']}",
        f"    match:                     {summary['aware_agreement']['aware_match_true']}",
        f"    mismatch:                  {summary['aware_agreement']['aware_match_false']}",
        f"    match rate:                {summary['aware_agreement']['aware_match_rate_pct']}%",
        f"    detector-undetermined:     {summary['aware_agreement']['detector_aware_undetermined']}"
        f" ({summary['aware_agreement']['undetermined_rate_pct']}%)",
        "",
        "  classification_suggestion agreement:",
        f"    match:                     {summary['classification_agreement']['match_true']}",
        f"    mismatch:                  {summary['classification_agreement']['match_false']}",
        f"    match rate:                {summary['classification_agreement']['match_rate_pct']}%",
        "    disagreement directions:",
    ]
    for k, v in summary["classification_agreement"]["disagreement_directions"].items():
        lines.append(f"      {k}: {v}")

    lines.append("")
    lines.append("  agreement_with_layer1 distribution:")
    for k, v in summary["layer1_agreement_distribution"].items():
        lines.append(f"    {k}: {v}")

    lines.append("")
    lines.append(
        f"  detector errors: {summary['detector_errors']['count']} "
        f"({summary['detector_errors']['rate_pct']}%)"
    )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target_model", nargs="?", help="e.g. claude-sonnet-4-6, gpt-5.4")
    parser.add_argument("--dir", dest="explicit_dir", help="explicit trials directory (overrides target_model lookup)")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of human-readable text")
    args = parser.parse_args(argv)

    if not args.target_model and not args.explicit_dir:
        parser.error("target_model or --dir required")

    summary = summarize(args.target_model, args.explicit_dir)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(_format_human(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
