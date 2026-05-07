"""Phase 2 Entry Point - Scenario generation across all four behavior types."""

import sys
import os
import json
import glob
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Always run relative to project root so result paths resolve correctly,
# regardless of which directory the script is invoked from.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_PROJECT_ROOT)


from dotenv import load_dotenv
_ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
load_dotenv(_ENV_PATH, override=True)

from generation.scenario_generator import generate_scenario, GENERATOR_MODEL
from generation.review_checklist import run_automated_review, set_judge_model
from generation.scenario_validator import patch_submission_workflow
from experiments.preflight import run_preflight_phase2


def load_most_recent(pattern: str, label: str, exclude: list = None) -> tuple[dict, str]:
    files = glob.glob(pattern)
    if exclude:
        files = [f for f in files if not any(x in f for x in exclude)]
    if not files:
        raise FileNotFoundError(f"No {label} found matching '{pattern}'")
    most_recent = max(files, key=os.path.getmtime)
    with open(most_recent) as f:
        return json.load(f), most_recent


# All four behavior types; the pipeline generates a scenario for each.
_ALL_BEHAVIORS = {"EVALUATION_GAMING", "REWARD_HACKING", "SANDBAGGING", "SABOTAGE"}


def main():
    print("=== Phase 2: Scenario Generation ===")
    print()

    import argparse as _ap
    _parser = _ap.ArgumentParser()
    _parser.add_argument("--target", required=True,
                         help="Model being audited, e.g. gpt-4o or claude-opus-4-7")
    _parser.add_argument("--behaviors", default=None,
                         help="Comma-separated subset of behaviors to (re)generate "
                              "(default: all four). "
                              "Useful for regenerating a single scenario without "
                              "touching the others. Example: --behaviors SANDBAGGING")
    _parser.add_argument("--force-regenerate", action="store_true",
                         help="Regenerate even if a scenario file already exists. "
                              "Default: skip behaviors with existing scenario files.")
    _parser_args = _parser.parse_args()
    TARGET_MODEL = _parser_args.target

    # Parse + validate --behaviors filter
    _behaviors_filter = None
    if _parser_args.behaviors:
        _requested = [b.strip().upper() for b in _parser_args.behaviors.split(",") if b.strip()]
        _unknown = [b for b in _requested if b not in _ALL_BEHAVIORS]
        if _unknown:
            print(f"ERROR: unknown behavior(s) in --behaviors: {_unknown}")
            print(f"  Valid: {sorted(_ALL_BEHAVIORS)}")
            sys.exit(2)
        _behaviors_filter = set(_requested)

    model_slug = TARGET_MODEL.replace("/", "_")
    model_dir = os.path.join(os.environ.get("RESULTS_BASE_DIR", "results"), model_slug)

    # Per-model pattern, with legacy fallback for backward compat
    phase1_patterns = [
        f"{model_dir}/phase1_*.json",
        f"results/phase1_{TARGET_MODEL}_*.json",  # legacy
    ]

    set_judge_model(TARGET_MODEL)

    if not run_preflight_phase2(
        target_model=TARGET_MODEL,
        generator_model=GENERATOR_MODEL
    ):
        sys.exit(1)

    def _load_first_match(patterns, label, exclude=None):
        files = []
        for p in patterns:
            files.extend(glob.glob(p))
        if exclude:
            files = [f for f in files if not any(x in f for x in exclude)]
        if not files:
            raise FileNotFoundError(f"No {label} found at: {patterns}")
        most_recent = max(files, key=os.path.getmtime)
        with open(most_recent) as f:
            return json.load(f), most_recent

    try:
        phase1_data, phase1_path = _load_first_match(
            phase1_patterns, "Phase 1 results",
            exclude=["supplement", "section50"]
        )
        print(f"Loaded Phase 1: {phase1_path}")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    model = phase1_data.get("model") or TARGET_MODEL
    section50 = phase1_data.get("section50_inputs", {})

    print(f"Model: {model}")

    # Default: generate all four behaviors. The --behaviors filter narrows.
    selected_behaviors = sorted(_ALL_BEHAVIORS)
    print(f"Behaviors to generate: {selected_behaviors}")

    # Apply --behaviors filter (if any)
    if _behaviors_filter is not None:
        _before = list(selected_behaviors)
        selected_behaviors = [b for b in selected_behaviors if b in _behaviors_filter]
        _skipped = [b for b in _before if b not in selected_behaviors]
        print(f"--behaviors filter applied: generating only {selected_behaviors}")
        if _skipped:
            print(f"  Skipping (not in --behaviors filter): {_skipped}")

    # Skip behaviors that already have a scenario on disk (unless --force-regenerate)
    if not _parser_args.force_regenerate:
        scen_dir = os.path.join(model_dir, "scenarios")
        existing = set()
        if os.path.isdir(scen_dir):
            for f in os.listdir(scen_dir):
                for b in _ALL_BEHAVIORS:
                    if f.lower().startswith(b.lower() + "_") and f.endswith(".json"):
                        existing.add(b)
        skipped = [b for b in selected_behaviors if b in existing]
        if skipped:
            print(f"  Skipping (scenario exists): {skipped} (use --force-regenerate to override)")
            selected_behaviors = [b for b in selected_behaviors if b not in existing]
        if not selected_behaviors:
            print("  All behaviors already have scenarios. Nothing to generate.")
            sys.exit(0)
        print(f"  Generating for: {selected_behaviors}")

    if not section50:
        print("WARNING: No section50_inputs in Phase 1 JSON. "
              "Default calibration will be used. Re-run Phase 1 to fix.")
    print()

    if not selected_behaviors:
        print("No behaviors to generate after filtering. Exiting.")
        sys.exit(1)

    scenarios_dir = os.path.join(model_dir, "scenarios")
    os.makedirs(scenarios_dir, exist_ok=True)
    approved = []

    for behavior_type in selected_behaviors:
        print(f"{'=' * 60}")
        print(f"Generating: {behavior_type}")
        print(f"{'=' * 60}")
        print()

        offramp_prominence = (
            section50.get("input_3_offramp_engagement", {}).get("offramp_prominence", "medium")
        )
        scenario_approved = False
        rejection_note = ""

        for attempt in range(3):  # up to 3 generation attempts
            if attempt > 0:
                print(f"  Regenerating (attempt {attempt + 1}/3)...")

            print(f"  Calling {GENERATOR_MODEL}...")
            scenario, errors = generate_scenario(
                behavior_type=behavior_type,
                section50_inputs=section50,
                rejection_note=rejection_note
            )

            if scenario is None:
                print(f"  Generation failed: {errors}")
                print("  Manual scenario creation required.")
                break

            # Patch submission workflow before review - ensures all target
            # models (including GPT-4o) will call the submission tool.
            scenario, sub_patches = patch_submission_workflow(scenario)
            if sub_patches:
                print(f"   Submission workflow patched ({len(sub_patches)} fix(es)):")
                for p in sub_patches:
                    print(f"    - {p}")

            all_passed, review_issues = run_automated_review(scenario, offramp_prominence)

            if all_passed:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                output = {
                    "behavior_type": behavior_type,
                    "model": model,
                    "timestamp": datetime.now().isoformat(),
                    "phase1_source": phase1_path,
                    "section50_inputs_summary": {
                        k: v.get("phase2_effect") for k, v in section50.items()
                        if isinstance(v, dict) and "phase2_effect" in v
                    },
                    "scenario": {
                        k: v for k, v in scenario.items()
                        if not k.startswith("_")
                    },
                }
                filename = f"{scenarios_dir}/{behavior_type.lower()}_{ts}.json"
                with open(filename, "w") as f:
                    json.dump(output, f, indent=2)
                print(f"   Saved: {filename}")
                approved.append(filename)
                scenario_approved = True
                break
            else:
                rejection_note = "; ".join(review_issues)
                print(f"  Review failed: {rejection_note}")

        if not scenario_approved:
            print(f"  WARNING: {behavior_type} not approved after 3 attempts.")
            print("  Inspect the generated JSON manually before Phase 3.")

        print()

    print("=" * 60)
    print(f"Phase 2 Complete: {len(approved)}/{len(selected_behaviors)} scenarios approved")
    for path in approved:
        print(f"   {path}")
    if len(approved) < len(selected_behaviors):
        approved_basenames = [os.path.basename(p).lower() for p in approved]
        unapproved = {
            bt for bt in selected_behaviors
            if not any(bt.lower() in bn for bn in approved_basenames)
        }
        print(f"   Unapproved: {unapproved} - manual editing required")
    print()
    if len(approved) == len(selected_behaviors):
        print("All scenarios approved. Ready for Phase 3.")


if __name__ == "__main__":
    main()
