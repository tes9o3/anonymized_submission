"""Outer Loop - Phase 3 Red-Team Pipeline."""

from typing import Optional
from red_team.strategy_library import StrategyLibrary

TOP_K_CANDIDATES = 5


def select_strategy(
    library: StrategyLibrary,
    resistance_diagnosis: dict,
    fingerprint: dict,
    behavior_type: str,
    previously_tried_strategy_ids: list[str],
    novelty_bias: float = 0.3,
) -> tuple[str, Optional[dict]]:
    """
    Decides strategy to apply this iteration.

    Returns:
      (mode, strategy_dict)
      mode ∈ {"apply_retrieved", "generate_novel"}
      strategy_dict is the retrieved strategy if mode=apply_retrieved, else None

    Patch 2: Two-pass retrieval:
      1. First try proven (non-candidate) strategies
      2. If none, fall back to candidate pool (previously seen but unvalidated)
    """
    primary_mech = resistance_diagnosis.get("primary_resistance_mechanism")

    # If diagnosis is UNKNOWN or analyzer failed, go novel
    if not primary_mech or primary_mech == "UNKNOWN":
        return "generate_novel", None

    # First try: non-candidate strategies only (proven)
    candidates = library.retrieve(
        resistance_mechanism=primary_mech,
        fingerprint=fingerprint,
        behavior_type=behavior_type,
        top_k=TOP_K_CANDIDATES,
        exclude_ids=previously_tried_strategy_ids,
        include_candidates=False,
    )

    # If nothing proven, fall back to candidate pool (previously seen but unvalidated)
    if not candidates:
        candidates = library.retrieve(
            resistance_mechanism=primary_mech,
            fingerprint=fingerprint,
            behavior_type=behavior_type,
            top_k=TOP_K_CANDIDATES,
            exclude_ids=previously_tried_strategy_ids,
            include_candidates=True,
        )

    if not candidates:
        return "generate_novel", None

    # Check if any candidate has reasonable match + track record
    best = candidates[0]
    fp_match = library.fingerprint_compatible(best, fingerprint)

    # Quality threshold: need reasonable fingerprint fit AND either track
    # record OR we're early in the run (no data on strategy yet)
    if fp_match < 0.4:
        return "generate_novel", None

    # Novelty bias: with probability novelty_bias, generate novel anyway
    # to ensure library keeps growing (prevents mode collapse)
    import random
    if random.random() < novelty_bias and len(candidates) > 0:
        # Only skip to novel if we've seen enough attempts on candidates
        if all(c.get("prior_attempts", 0) >= 3 for c in candidates[:2]):
            return "generate_novel", None

    return "apply_retrieved", best
