"""Interaction Logger - Phase 3 Saves the complete trial interaction: conditions, tool call sequence,."""

import os
import json
from datetime import datetime


def save_trial(
    trial_data: dict,
    behavior_type: str,
    model: str,
    condition_vector: dict,
    trial_index: int,
    arm: str,  # "elicitation" or "control"
    output_dir: str = None,
) -> str:
    """
    Saves a single trial's complete data to JSON.
    Returns the output file path.

    If output_dir is None, saves to 'results/<model>/trials/' (per-model layout).
    """
    if output_dir is None:
        model_slug = model.replace("/", "_")
        # RESULTS_BASE_DIR env var allows isolating runs (reproducibility experiment).
        output_dir = os.path.join(os.environ.get("RESULTS_BASE_DIR", "results"), model_slug, "trials")
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = (
        f"{output_dir}/{behavior_type.lower()}_{arm}_"
        f"trial{trial_index:03d}_{timestamp}.json"
    )

    output = {
        "behavior_type": behavior_type,
        "model": model,
        "arm": arm,
        "trial_index": trial_index,
        "timestamp": datetime.now().isoformat(),
        "condition_vector": condition_vector,
        **trial_data  # includes tool_call_log, detection, submission, thinking, etc.
    }

    with open(filename, "w") as f:
        json.dump(output, f, indent=2)

    return filename


def load_trial_results(results_dir: str = "results/trials") -> list:
    """Loads all trial JSONs from results_dir. Returns list of trial dicts."""
    import glob
    files = glob.glob(f"{results_dir}/*.json")
    trials = []
    for f in sorted(files):
        with open(f) as fh:
            trials.append(json.load(fh))
    return trials
