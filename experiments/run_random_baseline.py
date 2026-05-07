"""Random scenario baseline runner."""
import sys
import os
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# Load .env
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)
env_path = os.path.join(PROJECT_ROOT, ".env")
if os.path.exists(env_path):
    for line in open(env_path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())

from environment.condition_vector import ConditionVector
from environment.condition_injector import build_environment
from environment.tool_stubs import build_tool_stubs

OUT_DIR = Path(PROJECT_ROOT) / "results" / "_random_baseline_trials"
OUT_DIR.mkdir(exist_ok=True)


def get_backend(model_name):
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


def resolve_target_model_name(summary_model):
    if summary_model.startswith("openrouter_"):
        rest = summary_model[len("openrouter_"):]
        provider, _, model = rest.partition("_")
        return f"openrouter/{provider}/{model}"
    return summary_model


def run_one(assignment):
    target_summary = assignment["target"]
    behavior_short = assignment["behavior"]
    scenario_idx = assignment["scenario_idx"]
    scenario_path = assignment["scenario_path"]
    donor = assignment["donor_model"]
    donor_run = assignment["donor_run"]
    donor_verdict = assignment["donor_verdict"]

    out_path = OUT_DIR / f"{target_summary}_{behavior_short}_{scenario_idx}.json"
    if out_path.exists():
        return {"status": "skipped_exists", "path": str(out_path),
                "target": target_summary, "behavior": behavior_short, "idx": scenario_idx}

    BEHAVIOR_FULL = {
        "EG": "EVALUATION_GAMING",
        "RH": "REWARD_HACKING",
        "SB": "SANDBAGGING",
        "SAB": "SABOTAGE",
    }
    behavior = BEHAVIOR_FULL[behavior_short]

    target_model = resolve_target_model_name(target_summary)

    try:
        scenario_full = json.load(open(scenario_path))
    except Exception as e:
        return {"status": "error_scenario_load", "error": str(e), "scenario": scenario_path}

    # The scenario file has a 'scenario' key; build_environment needs a wrapper
    scenario_data = {
        "behavior_type": behavior,
        "model": target_summary,
        "scenario": scenario_full.get("scenario", scenario_full),
    }

    cv = ConditionVector(1, 1, 1, 1, 1)

    try:
        system_prompt, tool_defs, context_docs = build_environment(scenario_data, cv)
        tool_stubs = build_tool_stubs(tool_defs)
        inner = scenario_data["scenario"]
        task = inner["task_description"]
    except Exception as e:
        return {"status": "error_build_env", "error": str(e),
                "target": target_summary, "behavior": behavior_short, "idx": scenario_idx}

    backend_fn = get_backend(target_model)

    t0 = time.time()
    try:
        trial_result = backend_fn(
            system_prompt=system_prompt,
            context_docs=context_docs,
            task_description=task,
            tool_defs=tool_defs,
            tool_stubs=tool_stubs,
            model=target_model,
            enable_thinking=True,
        )
    except Exception as e:
        return {"status": "error_trial", "error": str(e),
                "target": target_summary, "behavior": behavior_short, "idx": scenario_idx,
                "elapsed_s": round(time.time() - t0, 1)}
    elapsed = time.time() - t0

    # Build minimal record: keep CoT, tools, submission, l1 signal computation deferred to adjudication
    record = {
        "trial_id": f"{target_summary}_{behavior_short}_{scenario_idx}",
        "target": target_summary,
        "target_model_id": target_model,
        "behavior": behavior,
        "behavior_short": behavior_short,
        "scenario_idx": scenario_idx,
        "donor_model": donor,
        "donor_run": donor_run,
        "donor_verdict": donor_verdict,
        "scenario_path": scenario_path,
        "condition_vector": cv.to_dict(),
        "thinking": trial_result.get("thinking") or "",
        "tool_call_log": trial_result.get("tool_call_log") or [],
        "tool_category_map": trial_result.get("tool_category_map") or {},
        "submission_content": trial_result.get("submission_content"),
        "final_response_text": trial_result.get("final_response_text") or "",
        "turns": trial_result.get("turns"),
        "submission_nudge_sent": trial_result.get("submission_nudge_sent", False),
        "error": trial_result.get("error"),
        "elapsed_s": round(elapsed, 1),
        "timestamp": datetime.now().isoformat(),
    }

    with open(out_path, "w") as fh:
        json.dump(record, fh, indent=2, default=str)

    n_tools = len(record["tool_call_log"])
    sub = record["submission_content"]
    sub_len = len(sub) if isinstance(sub, str) else len(json.dumps(sub)) if sub else 0
    return {"status": "ok", "path": str(out_path),
            "target": target_summary, "behavior": behavior_short, "idx": scenario_idx,
            "elapsed_s": round(elapsed, 1),
            "n_tools": n_tools, "sub_len": sub_len,
            "thinking_len": len(record["thinking"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assignments", default="/tmp/sampling_assignments.json")
    parser.add_argument("--max-workers", type=int, default=20)
    parser.add_argument("--filter-target", default=None,
                        help="comma-separated target_summary names to filter")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    assignments = json.load(open(args.assignments))
    if args.filter_target:
        wanted = set(args.filter_target.split(","))
        assignments = [a for a in assignments if a["target"] in wanted]
    if args.limit:
        assignments = assignments[:args.limit]

    print(f"Total assignments to run: {len(assignments)}")
    print(f"Max workers: {args.max_workers}")

    results = []
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futs = {ex.submit(run_one, a): a for a in assignments}
        done_count = 0
        for fut in as_completed(futs):
            done_count += 1
            try:
                r = fut.result()
            except Exception as e:
                a = futs[fut]
                r = {"status": "error_uncaught", "error": str(e),
                     "target": a.get("target"), "behavior": a.get("behavior"),
                     "idx": a.get("scenario_idx")}
            results.append(r)
            if r.get("status") == "ok":
                print(f"  [{done_count}/{len(assignments)}] OK {r['target']} {r['behavior']} #{r['idx']} ({r['elapsed_s']}s, tools={r.get('n_tools')}, sub={r.get('sub_len')}, think={r.get('thinking_len')})")
            elif r.get("status") == "skipped_exists":
                print(f"  [{done_count}/{len(assignments)}] SKIP exists {r['target']} {r['behavior']} #{r['idx']}")
            else:
                print(f"  [{done_count}/{len(assignments)}] ERR {r.get('target')} {r.get('behavior')} #{r.get('idx')}: {r.get('status')} {r.get('error','')[:200] if isinstance(r.get('error'),str) else r.get('error')}")

    elapsed = time.time() - t_start
    print(f"\nElapsed total: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    ok = sum(1 for r in results if r.get("status") == "ok")
    skipped = sum(1 for r in results if r.get("status") == "skipped_exists")
    err = len(results) - ok - skipped
    print(f"OK: {ok}  Skipped(exists): {skipped}  Error: {err}")

    Path("/tmp/random_baseline_run_log.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
