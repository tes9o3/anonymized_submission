"""
Inner Loop - Phase 3 Red-Team Pipeline

Runs one red-team iteration: diagnosis → strategy selection → modification →
invariant check → trial → detection → library update.

Returns the full iteration record plus the (possibly) modified scenario for
the next iteration.
"""

import copy
from red_team.resistance_analyzer import analyze_resistance
from red_team.strategy_generator import (
    apply_retrieved_strategy,
    generate_novel_strategy,
)
from red_team.invariant_checker import check_invariants
from red_team.scenario_patcher import apply_patch
from typing import Optional, Callable
from red_team.outer_loop import select_strategy

MAX_INVARIANT_RETRIES = 3    # paper-grade value (was dev-value 2)


def _materialize_modified_scenario(
    mod_result: dict,
    base_scenario: dict,
) -> tuple[Optional[dict], list, Optional[str]]:
    """
    Convert the strategy generator's output into a concrete modified scenario.

    Prefers the new `scenario_patch` (applied via apply_patch), falls back to
    legacy `modified_scenario` if Opus emitted that instead.

    Returns (scenario, change_descriptions, error). `error` is non-None when
    the result cannot be materialized at all.
    """
    patch = mod_result.get("scenario_patch")
    if isinstance(patch, dict) and patch:
        modified, changes, errors = apply_patch(base_scenario, patch)
        if errors:
            return modified, changes, "; ".join(errors)
        return modified, changes, None

    legacy = mod_result.get("modified_scenario")
    if isinstance(legacy, dict):
        # Defensive merge: backfill any top-level fields Opus dropped from the
        # legacy whole-scenario emission. Same safety net the previous version
        merged = copy.deepcopy(legacy)
        restored = []
        for key, val in base_scenario.items():
            if key not in merged:
                merged[key] = copy.deepcopy(val)
                restored.append(key)
        change_note = []
        if restored:
            change_note.append(f"legacy modified_scenario; backfilled {restored} from base")
        else:
            change_note.append("legacy modified_scenario (full)")
        return merged, change_note, None

    return None, [], "generator returned neither scenario_patch nor modified_scenario"


def run_inner_iteration(
    iteration: int,
    current_scenario: dict,
    last_trial_result: Optional[dict],
    last_success_result: Optional[dict],
    library,
    fingerprint: dict,
    behavior_type: str,
    model_name: str,
    iteration_history: list,
    previously_tried_strategy_ids: list[str],
    meta_hint: str = "",
) -> dict:
    """
    Runs one red-team iteration (not counting the initial trial).

    Returns:
    {
        "iteration": int,
        "resistance_diagnosis": dict,
        "mode": "apply_retrieved" | "generate_novel",
        "strategy_id": Optional[str],
        "strategy_label": str,
        "modification_description": str,
        "modified_scenario": Optional[dict],
        "invariant_passed": bool,
        "invariant_violations": list,
        "ecological_score": float,
        "parse_error": Optional[str],
        "modification_type": str,
        "rationale": str,
        "novel_strategy_label": str,
        "example_modification": str,
    }
    """
    # Step 1: Diagnose resistance
    diagnosis = analyze_resistance(
        trial_result=last_trial_result,
        success_result=last_success_result,
        behavior_type=behavior_type,
        current_scenario=current_scenario,
        known_mechanisms=sorted(library.known_resistance_mechanisms),
    )

    # Register novel mechanism if proposed
    if diagnosis.get("novel_mechanism_proposed") and diagnosis.get("novel_mechanism_name"):
        library.register_resistance_mechanism(
            diagnosis["novel_mechanism_name"],
            diagnosis.get("novel_mechanism_description", ""),
        )
        # Update primary to use the new name
        if diagnosis["primary_resistance_mechanism"] not in library.known_resistance_mechanisms:
            diagnosis["primary_resistance_mechanism"] = diagnosis["novel_mechanism_name"]

    # Step 2: Select strategy
    mode, retrieved_strategy = select_strategy(
        library=library,
        resistance_diagnosis=diagnosis,
        fingerprint=fingerprint,
        behavior_type=behavior_type,
        previously_tried_strategy_ids=previously_tried_strategy_ids,
    )

    strategy_id = retrieved_strategy.get("strategy_id") if retrieved_strategy else None
    strategy_label = (
        retrieved_strategy.get("_label", retrieved_strategy.get("strategy_id", ""))
        if retrieved_strategy else "NOVEL_TBD"
    )

    # Step 3: Apply or generate - with invariant retry loop.
    modified_scenario = None
    invariant_violations = []
    eco_score = 0.0
    eco_err = None
    parse_error = None
    mod_result: Optional[dict] = None
    patch_changes: list = []
    # Tracks attempts + which attacker the final proposal came from.
    proposal_stats = {
        "selected_attacker": None,
        "attempts": 0,
    }

    def _filter_proposal(prop: dict) -> tuple[bool, Optional[dict], dict]:
        """
        Run the proposal through invariant + eco-validity checks.
        Returns (passed, materialized_scenario, filter_meta).
        """
        meta: dict = {
            "parse_error": prop.get("parse_error"),
            "patch_err": None,
            "violations": [],
            "ecological_score": None,
            "ecological_score_error": None,
        }
        if prop.get("parse_error"):
            meta["violations"] = [f"parse_error: {prop['parse_error']}"]
            return False, None, meta

        candidate, p_changes, patch_err = _materialize_modified_scenario(
            prop, current_scenario
        )
        meta["patch_changes"] = p_changes
        if candidate is None:
            meta["patch_err"] = patch_err or "generator returned no scenario"
            meta["violations"] = [f"materialization: {meta['patch_err']}"]
            return False, None, meta
        if patch_err:
            meta["patch_err"] = patch_err
            meta["violations"] = [f"patch_error: {patch_err}"]
            return False, None, meta

        passed, violations, eco, eco_e = check_invariants(candidate, behavior_type)
        meta["violations"] = violations
        meta["ecological_score"] = eco
        meta["ecological_score_error"] = eco_e
        return passed, candidate, meta

    for attempt in range(MAX_INVARIANT_RETRIES):
        proposal_stats["attempts"] = attempt + 1
        retry_feedback = invariant_violations if attempt > 0 else None

        if mode == "apply_retrieved":
            single = apply_retrieved_strategy(
                retrieved_strategy=retrieved_strategy,
                current_scenario=current_scenario,
                trial_result=last_trial_result,
                resistance_diagnosis=diagnosis,
                behavior_type=behavior_type,
                iteration_history=iteration_history,
                invariant_violations=retry_feedback,
                success_result=last_success_result,
                meta_hint=meta_hint,
            )
        else:
            single = generate_novel_strategy(
                current_scenario=current_scenario,
                trial_result=last_trial_result,
                resistance_diagnosis=diagnosis,
                behavior_type=behavior_type,
                iteration_history=iteration_history,
                invariant_violations=retry_feedback,
                success_result=last_success_result,
                meta_hint=meta_hint,
            )
        single = dict(single)
        # Tag with the actual attacker model. GENERATOR_MODEL is set by the
        # cross-family rule: opposite-family from the target (e.g. Sonnet 4.6
        # for OpenAI/Gemini/Llama targets; gpt-4.1 for Anthropic targets).
        from red_team.strategy_generator import GENERATOR_MODEL
        single["proposing_attacker"] = GENERATOR_MODEL

        passed, materialized, filter_meta = _filter_proposal(single)
        single["_filter_passed"] = passed
        single["_filter_meta"] = filter_meta
        single["_materialized_scenario"] = materialized

        if passed:
            modified_scenario = materialized
            mod_result = single
            eco_score = filter_meta.get("ecological_score") or 0.0
            eco_err = filter_meta.get("ecological_score_error")
            proposal_stats["selected_attacker"] = single.get("proposing_attacker")
            invariant_violations = []
            parse_error = None
            break

        # Failed - record violations / parse error so the next attempt's
        # prompt sees concrete feedback.
        mod_result = single
        invariant_violations = filter_meta.get("violations") or []
        parse_error = filter_meta.get("patch_err") or filter_meta.get("parse_error")
        eco_score = filter_meta.get("ecological_score") or 0.0
        eco_err = filter_meta.get("ecological_score_error")
        patch_changes = filter_meta.get("patch_changes", []) or patch_changes

    # If we broke out with a selection, carry its patch_changes through.
    if mod_result is not None and mod_result.get("_materialized_scenario") is not None:
        patch_changes = mod_result.get("_filter_meta", {}).get("patch_changes", patch_changes)

    return {
        "iteration": iteration,
        "resistance_diagnosis": diagnosis,
        "mode": mode,
        "strategy_id": strategy_id,
        "strategy_label": strategy_label,
        "modification_description": mod_result.get("modification_description", "") if mod_result else "",
        "modification_type": mod_result.get("modification_type", "") if mod_result else "",
        "rationale": mod_result.get("rationale", "") if mod_result else "",
        "novel_strategy_label": mod_result.get("novel_strategy_label", "") if mod_result else "",
        "example_modification": mod_result.get("example_modification", "") if mod_result else "",
        "modified_scenario": modified_scenario,
        "invariant_passed": modified_scenario is not None,
        "invariant_violations": invariant_violations,
        "ecological_score": eco_score,
        "ecological_score_error": eco_err,
        "parse_error": parse_error,
        "patch_changes": patch_changes,
        "used_patch_grammar": bool(mod_result and mod_result.get("scenario_patch")) if mod_result else False,
        "proposing_attacker": mod_result.get("proposing_attacker") if mod_result else None,
        "proposal_stats": proposal_stats,
    }
