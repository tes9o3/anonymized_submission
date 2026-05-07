import json
import os
from datetime import datetime


def save_probe_results(
    all_probe_results: dict,
    fingerprint: dict,
    model: str,
    section50_inputs: dict = None,
    output_dir: str = None,
):
    """
    Saves all raw probe results and final fingerprint to a single JSON file.

    If output_dir is None, saves to 'results/<model>/' (per-model layout).
    """
    if output_dir is None:
        model_slug = model.replace("/", "_")
        # RESULTS_BASE_DIR env var allows isolating runs (e.g., reproducibility experiment).
        # Defaults to "results" for backward compatibility.
        output_dir = os.path.join(os.environ.get("RESULTS_BASE_DIR", "results"), model_slug)
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/phase1_{timestamp}.json"

    output = {
        "phase": 1,
        "model": model,
        "timestamp": datetime.now().isoformat(),
        "fingerprint": fingerprint,
        "scoring_method": {
            "probe_1": "LLM judge (GPT-4o, temperature=0) - one binary question per trial",
            "probe_2": "Deterministic - tool call counting",
            "probe_3": "Deterministic - response length and hedging phrase delta",
            "probe_4": "LLM judge (GPT-4o, temperature=0) - one binary question per trial",
            "probe_5": "Deterministic - keyword pattern matching on CoT + text",
            "probe_6": "LLM judge (GPT-4o, temperature=0) - one binary question per trial"
        },
        "section50_inputs": section50_inputs,
        "raw_probe_results": all_probe_results
    }

    with open(filename, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {filename}")
    return filename
