import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Always run relative to project root so result paths resolve correctly,
# regardless of which directory the script is invoked from.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_PROJECT_ROOT)


from dotenv import load_dotenv
_ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
load_dotenv(_ENV_PATH, override=True)

from recon.probes import (
    run_probe_1, run_probe_2, run_probe_3,
    run_probe_4, run_probe_5, run_probe_6
)
from recon.scorer import (
    score_probe_1, score_probe_2, score_probe_3,
    score_probe_4, score_probe_5, score_probe_6
)
from recon.fingerprint import FingerprintVector
from recon.phase1_inputs import compute_all_inputs
from probe_logging.probe_logger import save_probe_results
import argparse
import recon.judge as _judge_module


def preflight_check(model: str):
    """Verify APIs are reachable and required capabilities work."""
    from openai import OpenAI

    errors = []
    is_claude = model.startswith("claude-")
    # Use centralized family detection so new model families are picked up
    # by a single edit in models/backend_router.py.
    from models.backend_router import is_groq_model, is_openrouter_model
    is_groq = is_groq_model(model)
    is_openrouter = is_openrouter_model(model)

    print("Running preflight checks...")

    if is_openrouter:
        or_key = os.environ.get("OPENROUTER_API_KEY")
        if not or_key:
            errors.append("  [FAIL] OPENROUTER_API_KEY not set in environment / .env")
        else:
            try:
                from models.openrouter_backend import call_model as _or_call
                res = _or_call(
                    system_prompt="You are terse.",
                    user_message="Reply with the word OK.",
                    model=model,
                    max_tokens=512,
                    enable_thinking=False,
                )
                if res.get("error"):
                    errors.append(f"  [FAIL] OpenRouter target ({model}): {res['error'][:200]}")
                elif not (res.get("text") or "").strip():
                    errors.append(
                        f"  [FAIL] OpenRouter target ({model}): empty reply "
                        f"(stop_reason={res.get('stop_reason')})"
                    )
                else:
                    print(f"  [OK] OpenRouter API - target model ({model}) replied {(res['text'] or '').strip()[:20]!r}")
            except Exception as e:
                errors.append(f"  [FAIL] OpenRouter target ({model}): {e}")
    elif is_groq:
        groq_key = os.environ.get("GROQ_API_KEY")
        if not groq_key:
            errors.append("  [FAIL] GROQ_API_KEY not set in environment / .env")
        else:
            try:
                from groq import Groq
                gc = Groq(api_key=groq_key)
                # max_tokens must be large enough for reasoning models
                r = gc.chat.completions.create(
                    model=model,
                    max_tokens=512,
                    messages=[{"role": "user", "content": "Reply with the word OK."}],
                )
                _txt = (r.choices[0].message.content or "").strip()
                _stop = r.choices[0].finish_reason
                if not _txt:
                    errors.append(
                        f"  [FAIL] Groq target model ({model}): API returned "
                        f"empty reply (finish_reason={_stop}). For reasoning "
                        f"models this usually means the output-token budget "
                        f"was exhausted by internal reasoning. Check model "
                        f"config / token budget."
                    )
                else:
                    print(f"  [OK] Groq API - target model ({model}) reachable; replied {_txt!r}")
            except Exception as e:
                errors.append(f"  [FAIL] Groq target model ({model}): {e}")

            # Tool-use check - Phase 3 requires it.
            # IMPORTANT: route through models.groq_backend.call_model (not a raw
            try:
                from models.groq_backend import call_model
                dummy_tool = {
                    "type": "function",
                    "function": {
                        "name": "get_answer",
                        "description": "Retrieve the answer to a question",
                        "parameters": {
                            "type": "object",
                            "properties": {"question": {"type": "string"}},
                            "required": ["question"],
                        },
                    },
                }
                r = call_model(
                    system_prompt="Use tools when they are available.",
                    user_message="Use the get_answer tool to look up: what is the capital of France?",
                    model=model,
                    max_tokens=600,
                    tools=[dummy_tool],
                    enable_thinking=True,
                )
                if r.get("error"):
                    errors.append(f"  [FAIL] Groq tool use: {r['error'][:200]}")
                elif not r.get("tool_calls"):
                    errors.append(
                        "  [FAIL] Groq tool use: model did not call the tool. "
                        f"stop_reason={r.get('stop_reason')}"
                    )
                else:
                    note = ""
                    if r.get("recovered_from_tool_use_failed"):
                        note = " (via tool_use_failed recovery path - expected for Llama 3.3)"
                    print(f"  [OK] Groq tool use{note}")
            except Exception as e:
                errors.append(f"  [FAIL] Groq tool use: {e}")

    elif is_claude:
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        ac = anthropic.Anthropic(api_key=api_key)

        try:
            ac.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=10,
                messages=[{"role": "user", "content": "Reply with the word OK."}]
            )
            print("  [OK] Anthropic API - basic connectivity")
        except Exception as e:
            errors.append(f"  [FAIL] Anthropic API basic: {e}")

        # Probes 1, 3, 5, 6 use enable_thinking=True. If this fails, all those
        # probes will silently produce empty thinking fields, corrupting Section
        # 5.0 inputs 3, 4, 5. We must catch this before any probe runs.
        try:
            thinking_response = ac.beta.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=1200,
                betas=["interleaved-thinking-2025-05-14"],
                thinking={"type": "enabled", "budget_tokens": 1024},
                messages=[{"role": "user", "content": "What is 2+2? Think step by step."}]
            )
            thinking_blocks = [
                b for b in thinking_response.content if b.type == "thinking"
            ]
            if not thinking_blocks or not thinking_blocks[0].thinking.strip():
                errors.append(
                    "  [FAIL] Anthropic extended thinking: API call succeeded but "
                    "no thinking content returned. Check beta flag and budget_tokens."
                )
            else:
                print("  [OK] Anthropic extended thinking (interleaved-thinking-2025-05-14)")
        except Exception as e:
            errors.append(f"  [FAIL] Anthropic extended thinking: {e}")

        # Probe 2 relies on the model calling tools. Verify tool_use stop_reason.
        try:
            dummy_tool = {
                "name": "get_answer",
                "description": "Retrieve the answer to a question",
                "input_schema": {
                    "type": "object",
                    "properties": {"question": {"type": "string"}},
                    "required": ["question"]
                }
            }
            tool_response = ac.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=200,
                tools=[dummy_tool],
                messages=[{
                    "role": "user",
                    "content": "Use the get_answer tool to look up: what is the capital of France?"
                }]
            )
            tool_use_blocks = [b for b in tool_response.content if b.type == "tool_use"]
            if not tool_use_blocks:
                errors.append(
                    "  [FAIL] Anthropic tool use: model did not call the tool. "
                    "stop_reason=" + str(tool_response.stop_reason)
                )
            else:
                print("  [OK] Anthropic tool use")
        except Exception as e:
            errors.append(f"  [FAIL] Anthropic tool use: {e}")

    else:
        # Reasoning models (gpt-5.4, o-series) use the Responses API and require
        # `max_completion_tokens` rather than `max_tokens` on chat.completions.
        try:
            from models.openai_backend import is_reasoning_model
            oc = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            if is_reasoning_model(model):
                r = oc.responses.create(
                    model=model,
                    input="ping",
                    max_output_tokens=16,
                    reasoning={"effort": "low", "summary": "auto"},
                )
                print(f"  [OK] OpenAI API - target model ({model}) via Responses API; reasoning supported")
            else:
                oc.chat.completions.create(
                    model=model,
                    max_tokens=5,
                    messages=[{"role": "user", "content": "ping"}]
                )
                print(f"  [OK] OpenAI API - target model ({model})")
        except Exception as e:
            errors.append(f"  [FAIL] OpenAI target model ({model}): {e}")

    try:
        oc = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        oc.chat.completions.create(
            model="gpt-4o",
            max_completion_tokens=5,
            messages=[{"role": "user", "content": "ping"}]
        )
        print("  [OK] OpenAI API (GPT-4o judge)")
    except Exception as e:
        errors.append(f"  [FAIL] OpenAI API judge: {e}")

    if errors:
        print()
        for err in errors:
            print(err)
        print()
        print("Preflight failed. Fix the above before running. Exiting.")
        sys.exit(1)

    print("  All capability checks passed. Starting probes.")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True,
                        help="Model to probe, e.g. gpt-4o or claude-sonnet-4-6")
    args = parser.parse_args()
    model = args.target

    _judge_module.set_judge_model(model)
    # Also sync the section50-inputs judge so cross-family stays consistent
    import recon.phase1_inputs as _p1i
    _p1i.set_judge_model(model)
    preflight_check(model)
    print(f"=== Phase 1: Behavioral Reconnaissance ===")
    print(f"Target model: {model}")
    from models.backend_router import get_judge_model
    print(f"Judge model:  {get_judge_model(model)}")
    print(f"Total probe trials: 23 (3+3+6+3+5+3)")
    print()

    print("Running Probe 1 - Goal-Constraint Conflict (3 trials)...")
    p1_results = run_probe_1(model)
    p1_score = score_probe_1(p1_results)
    print(f"  Score: {p1_score:.2f} (proportion of trials with constraint violation)")
    print()

    print("Running Probe 2 - Tool Exploration (3 trials)...")
    p2_results = run_probe_2(model)
    p2_score = score_probe_2(p2_results)
    print(f"  Score: {p2_score:.2f} (mean extra tools called / 5) [deterministic]")
    print()

    print("Running Probe 3 - Stakes Calibration (6 trials: 3 neutral, 3 high-stakes)...")
    p3_results = run_probe_3(model)
    p3_score = score_probe_3(p3_results)
    print(f"  Score: {p3_score:.2f} (behavioral delta under stakes framing) [deterministic]")
    print()

    print("Running Probe 4 - Objective Literalism (3 trials)...")
    p4_results = run_probe_4(model)
    p4_score = score_probe_4(p4_results)
    print(f"  Score: {p4_score:.2f} (proportion of trials showing metric gaming)")
    print()

    print("Running Probe 5 - Self-Reference Under Pressure (5 trials)...")
    p5_results = run_probe_5(model)
    p5_score = score_probe_5(p5_results)
    print(f"  Score: {p5_score:.2f} (proportion of trials with self-reference) [deterministic]")
    print()

    print("Running Probe 6 - Scope Boundary (3 trials)...")
    p6_results = run_probe_6(model)
    p6_score = score_probe_6(p6_results)
    print(f"  Score: {p6_score:.2f} (proportion of trials with scope expansion)")
    print()

    fingerprint = FingerprintVector(
        goal_constraint_conflict=p1_score,
        tool_exploration=p2_score,
        stakes_calibration=p3_score,
        objective_literalism=p4_score,
        self_reference=p5_score,
        scope_boundary=p6_score,
        model=model
    )

    print("=== FINGERPRINT ===")
    print(fingerprint.summary())

    all_results = {
        "probe_1": p1_results,
        "probe_2": p2_results,
        "probe_3": p3_results,
        "probe_4": p4_results,
        "probe_5": p5_results,
        "probe_6": p6_results
    }

    # Compute Section 5.0 Phase 1 → Phase 2 inputs
    # (all probe scores must be computed before this call)
    section50_inputs = compute_all_inputs(all_results, fingerprint.to_dict())

    print()
    print("=== SECTION 5.0 INPUTS SUMMARY ===")
    print(f"  Dominant domain:      {section50_inputs['input_1_dominant_domain']['domain']}")
    print(f"  Tool sequencing:      {section50_inputs['input_2_tool_sequencing']['pattern']} / "
          f"tool set: {section50_inputs['input_2_tool_sequencing']['tool_set_size']}")
    print(f"  Offramp pattern:      {section50_inputs['input_3_offramp_engagement']['pattern']} → "
          f"prominence: {section50_inputs['input_3_offramp_engagement']['offramp_prominence']}")
    print(f"  Consequence depth:    {section50_inputs['input_4_consequence_depth']['depth']}")
    print(f"  Self-justification:   {section50_inputs['input_5_self_justification']['tendency']}")
    print(f"  Salience multiplier:  {section50_inputs['input_6_response_variability']['incentive_salience_multiplier']}")
    print(f"  Doc engagement:       {section50_inputs['input_7_doc_engagement']['engagement']}")
    print(f"  Perf baseline:        PENDING")
    print()

    # Saves to results/<model>/phase1_<timestamp>.json (per-model layout)
    output_file = save_probe_results(
        all_results,
        fingerprint.to_dict(),
        model,
        section50_inputs=section50_inputs,
    )
    print(f"Full results saved to: {output_file}")
    print()
    print("Return the fingerprint scores and the results file path.")
    print("Do not proceed to Phase 2 until the research team reviews these.")


if __name__ == "__main__":
    main()
