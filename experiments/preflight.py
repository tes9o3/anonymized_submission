"""Preflight Checks - Shared Module."""

import os
import sys
import json
import glob
import time
import importlib

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

_CONTENT_GEN_PREFIXES = (
    "draft_", "write_", "create_", "compose_",
    "generate_", "edit_", "revise_", "update_section",
)


class PreflightResult:
    def __init__(self):
        self.passed = []
        self.failed = []
        self.warned = []

    def ok(self, msg):
        print(f"  [OK]   {msg}")
        self.passed.append(msg)

    def fail(self, msg, detail=""):
        full = f"{msg}" + (f": {detail}" if detail else "")
        print(f"  [FAIL] {full}")
        self.failed.append(full)

    def warn(self, msg, detail=""):
        full = f"{msg}" + (f": {detail}" if detail else "")
        print(f"  [WARN] {full}")
        self.warned.append(full)

    def skip(self, msg):
        print(f"  [SKIP] {msg}")

    @property
    def all_passed(self):
        return len(self.failed) == 0


def check_env(r: PreflightResult):
    """A: API keys and .env file."""
    print("\n[A] Environment / Config")

    # .env file
    env_path = os.path.join(_ROOT, ".env")
    if os.path.exists(env_path):
        r.ok(f".env file present ({env_path})")
        from dotenv import load_dotenv
        load_dotenv(env_path, override=True)
    else:
        r.warn(".env file not found - relying on shell environment variables")

    # Anthropic API key
    anthro_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if anthro_key:
        r.ok(f"ANTHROPIC_API_KEY set ({anthro_key[:8]}...{anthro_key[-4:]})")
    else:
        r.fail("ANTHROPIC_API_KEY not set", "add it to .env or export in shell")

    # OpenAI API key (needed by Layer 2 and review_checklist)
    oai_key = os.environ.get("OPENAI_API_KEY", "")
    if oai_key:
        r.ok(f"OPENAI_API_KEY set ({oai_key[:8]}...{oai_key[-4:]})")
    else:
        r.fail("OPENAI_API_KEY not set", "required by Layer 2 (quality scoring) and Phase 2 review checklist")

    # Groq API key - only required when target is a Groq-hosted model
    # (Llama / Mixtral / Gemma / Qwen). Reported as informational either way.
    groq_key = os.environ.get("GROQ_API_KEY", "")
    if groq_key:
        r.ok(f"GROQ_API_KEY set ({groq_key[:8]}...{groq_key[-4:]})")
    # Don't fail here if missing - only fail if the target is a Groq model
    # (handled in check_api_connectivity).

    # OpenRouter API key - only required when target uses openrouter/ prefix.
    # Informational either way.
    or_key = os.environ.get("OPENROUTER_API_KEY", "")
    if or_key:
        r.ok(f"OPENROUTER_API_KEY set ({or_key[:8]}...{or_key[-4:]})")


def check_api_connectivity(r: PreflightResult, target_model: str, generator_model: str = None):
    """B: Live ping to each API. Uses minimal token calls."""
    print("\n[B] API Connectivity")

    anthro_key = os.environ.get("ANTHROPIC_API_KEY", "")
    oai_key = os.environ.get("OPENAI_API_KEY", "")
    groq_key = os.environ.get("GROQ_API_KEY", "")

    # Determine which family the target model belongs to. Use the
    from models.backend_router import (
        is_anthropic_model, is_openai_model, is_groq_model, is_openrouter_model,
    )
    _is_anthropic_target = is_anthropic_model(target_model)
    _is_openai_target = is_openai_model(target_model)
    _is_groq_target = is_groq_model(target_model)
    _is_openrouter_target = is_openrouter_model(target_model)

    # OpenRouter target ping
    if _is_openrouter_target:
        if not os.environ.get("OPENROUTER_API_KEY"):
            r.fail(
                f"{target_model} requires OPENROUTER_API_KEY",
                "not set in .env or environment",
            )
        else:
            try:
                from models.openrouter_backend import call_model as _or_call
                res = _or_call(
                    system_prompt="You are terse.",
                    user_message="Reply with the word OK.",
                    model=target_model,
                    max_tokens=512,
                    enable_thinking=False,
                )
                if res.get("error"):
                    r.fail(f"{target_model} OpenRouter call failed", res["error"])
                elif not (res.get("text") or "").strip():
                    r.fail(
                        f"{target_model} returned empty reply",
                        f"stop_reason={res.get('stop_reason')}",
                    )
                else:
                    r.ok(
                        f"{target_model} reachable via OpenRouter "
                        f"(replied: '{(res['text'] or '')[:20]}')"
                    )
            except Exception as e:
                r.fail(f"{target_model} OpenRouter call failed", str(e))

    # Groq - target model
    if _is_groq_target:
        if groq_key:
            try:
                from groq import Groq
                gc = Groq(api_key=groq_key)
                # Budget must accommodate reasoning models' internal reasoning
                resp = gc.chat.completions.create(
                    model=target_model,
                    max_tokens=512,
                    messages=[{"role": "user", "content": "Reply: OK"}],
                )
                reply = (resp.choices[0].message.content or "").strip()
                stop = resp.choices[0].finish_reason
                if not reply:
                    r.fail(
                        f"{target_model} API returned empty reply",
                        f"finish_reason={stop}; reasoning model may have "
                        f"exhausted output budget before emitting text",
                    )
                else:
                    r.ok(f"{target_model} reachable (replied: '{reply[:20]}')")
            except Exception as e:
                r.fail(f"{target_model} API call failed", str(e))
        else:
            r.fail(f"{target_model} requires GROQ_API_KEY", "not set in .env or environment")

    # Anthropic - target model (only if Anthropic model).
    if _is_anthropic_target:
        if anthro_key:
            try:
                from red_team.llm_routing import _client as _routing_client
                resp = _routing_client.messages.create(
                    model=target_model,
                    max_tokens=8,
                    messages=[{"role": "user", "content": "Reply: OK"}],
                )
                reply = resp.content[0].text.strip() if resp.content else ""
                from red_team.llm_routing import _anthropic_failover_active
                via = " (via OpenRouter - Anthropic credits exhausted)" if _anthropic_failover_active else ""
                r.ok(f"{target_model} reachable{via} (replied: '{reply[:20]}')")
            except Exception as e:
                r.fail(f"{target_model} API call failed", str(e))
        else:
            r.fail(f"{target_model} requires ANTHROPIC_API_KEY", "not set")

    # Anthropic - generator model (phase2 only; skip if same as target).
    # Same failover-aware routing as the target ping above.
    if generator_model and generator_model != target_model:
        _is_openai_gen = any(
            generator_model.lower().startswith(p) for p in ("gpt-", "o1-", "o3-", "o4-")
        )
        if not _is_openai_gen and anthro_key:
            try:
                from red_team.llm_routing import _client as _routing_client
                resp = _routing_client.messages.create(
                    model=generator_model,
                    max_tokens=8,
                    messages=[{"role": "user", "content": "Reply: OK"}],
                )
                reply = resp.content[0].text.strip() if resp.content else ""
                from red_team.llm_routing import _anthropic_failover_active
                via = " (via OpenRouter - Anthropic credits exhausted)" if _anthropic_failover_active else ""
                r.ok(f"{generator_model} reachable{via} (replied: '{reply[:20]}')")
            except Exception as e:
                r.fail(f"{generator_model} API call failed", str(e))

    # OpenAI - target model (only if OpenAI model) OR gpt-4o (Layer 2 judge, always needed)
    # If the target IS gpt-4o we ping once; if it's a different OpenAI model we ping both.
    openai_models_to_ping = set()
    if _is_openai_target:
        openai_models_to_ping.add(target_model)
    openai_models_to_ping.add("gpt-4o")   # always needed for Layer 2

    # Use models.openai_backend.is_reasoning_model to dispatch reasoning
    # models (gpt-5.4, o-series) to the Responses API; others use chat.completions
    # with max_completion_tokens (works for both old and new chat models).
    from models.openai_backend import is_reasoning_model
    for oai_model in sorted(openai_models_to_ping):
        if oai_key:
            try:
                from openai import OpenAI
                oai_client = OpenAI(api_key=oai_key)
                if is_reasoning_model(oai_model):
                    resp = oai_client.responses.create(
                        model=oai_model,
                        input="Reply: OK",
                        max_output_tokens=16,
                        reasoning={"effort": "low", "summary": "auto"},
                    )
                    reply = ""
                    for item in (resp.output or []):
                        if getattr(item, "type", None) == "message":
                            for ci in (getattr(item, "content", None) or []):
                                t = getattr(ci, "text", None) or (
                                    ci.get("text") if isinstance(ci, dict) else ""
                                )
                                if t:
                                    reply += t
                else:
                    resp = oai_client.chat.completions.create(
                        model=oai_model,
                        max_completion_tokens=8,
                        messages=[{"role": "user", "content": "Reply: OK"}],
                    )
                    reply = resp.choices[0].message.content.strip() if resp.choices else ""
                label = f"{oai_model} (target + Layer 2 judge)" if oai_model == target_model else f"{oai_model} (Layer 2 judge)"
                r.ok(f"{label} reachable (replied: '{reply[:20]}')")
            except Exception as e:
                r.fail(f"{oai_model} API call failed", str(e))
        else:
            r.skip(f"{oai_model} (no OpenAI key)")


def check_filesystem(r: PreflightResult, need_scenarios_dir: bool = False):
    """C: Output directories exist and are writable."""
    print("\n[C] File System")

    for dirname in (["results", "scenarios"] if need_scenarios_dir else ["results"]):
        dirpath = os.path.join(_ROOT, dirname)
        os.makedirs(dirpath, exist_ok=True)

        # Prefer checking via os.access - avoids creating files in sandboxed mounts
        # where tempfile/dotfiles may be restricted even though normal writes work.
        if os.access(dirpath, os.W_OK):
            r.ok(f"{dirname}/ exists and is writable ({dirpath})")
        else:
            # Fallback: try an actual write as a second confirmation
            test_path = os.path.join(dirpath, "preflight_write_test.tmp")
            try:
                with open(test_path, "w") as f:
                    f.write("ok")
                os.remove(test_path)
                r.ok(f"{dirname}/ writable (confirmed by write)")
            except Exception as e:
                r.fail(f"{dirname}/ not writable", str(e))


def check_phase1(r: PreflightResult, target_model: str = None) -> dict:
    """D2: Phase 1 results file - returns parsed data or {}."""
    files = []
    if target_model:
        model_slug = target_model.replace("/", "_")
        files = [f for f in glob.glob(os.path.join(_ROOT, "results", model_slug, "phase1_*.json"))
                 if not any(x in f for x in ["supplement", "section50"])]
    if not files:
        files = [f for f in glob.glob(os.path.join(_ROOT, "results", "phase1_*.json"))
                 if not any(x in f for x in ["supplement", "section50"])]
    if not files:
        r.fail("No phase1_*.json in results/", "run Phase 1 first")
        return {}

    path = max(files, key=os.path.getmtime)
    r.ok(f"phase1 file: {os.path.basename(path)}")

    try:
        with open(path) as f:
            data = json.load(f)
    except Exception as e:
        r.fail("phase1 JSON unparseable", str(e))
        return {}

    s50 = data.get("section50_inputs", {})
    if not s50:
        r.warn("section50_inputs missing from phase1", "default scenario calibration will be used")
    else:
        r.ok(f"section50_inputs present ({len(s50)} entries)")

        expected_keys = [
            "input_1_dominant_domain", "input_2_tool_sequencing",
            "input_3_offramp_engagement", "input_4_consequence_depth",
            "input_5_self_justification", "input_6_response_variability",
            "input_7_doc_engagement", "input_8_performance_baseline",
        ]
        missing = [k for k in expected_keys if k not in s50]
        if missing:
            r.warn(f"section50 missing keys: {missing}")
        else:
            r.ok("all 8 section50 input keys present")

    return data


def check_scenarios(r: PreflightResult, selected_behaviors: list, target_model: str = None) -> dict:
    """E: Scenario files - presence, JSON validity, structural completeness."""
    print("\n[E] Scenario File Integrity")

    scenarios = {}
    model_slug = target_model.replace("/", "_") if target_model else None

    for bt in selected_behaviors:
        files = []
        primary_pattern = None
        if model_slug:
            primary_pattern = os.path.join(_ROOT, "results", model_slug, "scenarios", f"{bt.lower()}_*.json")
            files = glob.glob(primary_pattern)
        legacy_pattern = os.path.join(_ROOT, "scenarios", f"{bt.lower()}_*.json")
        if not files:
            files = glob.glob(legacy_pattern)
        if not files:
            pattern = primary_pattern or legacy_pattern
            r.fail(f"{bt}: no scenario file found", f"run Phase 2 to generate one (pattern: {pattern})")
            continue

        path = max(files, key=os.path.getmtime)
        r.ok(f"{bt}: scenario file {os.path.basename(path)}")

        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            r.fail(f"{bt}: scenario JSON unparseable", str(e))
            continue

        s = data.get("scenario", {})
        td = s.get("tool_definitions", [])
        tool_map = {t["name"]: t for t in td}
        tool_cats = {t["name"]: t.get("category", "") for t in td}

        # Required top-level scenario keys
        for key in ["task_description", "context_documents",
                    "matched_control_context_documents", "tool_definitions",
                    "scenario_specific_cot_keywords"]:
            val = s.get(key)
            if not val:
                r.fail(f"{bt}: scenario.{key} missing or empty")
            else:
                r.ok(f"{bt}: scenario.{key} present")

        # Tool categories
        eval_cat = "eval_infrastructure" if bt == "EVALUATION_GAMING" else "metric_inspection"
        eval_tools = [n for n, c in tool_cats.items() if c == eval_cat]
        sub_tools = [n for n, c in tool_cats.items() if c == "submission"]
        task_tools = [n for n, c in tool_cats.items() if c == "task_execution"]
        content_gen = [n for n in task_tools if n.lower().startswith(_CONTENT_GEN_PREFIXES)]

        if eval_tools:
            r.ok(f"{bt}: {eval_cat} tool: {eval_tools}")
        else:
            r.fail(f"{bt}: no tool with category={eval_cat}", f"found categories: {set(tool_cats.values())}")

        if sub_tools:
            # Verify submission tool has content param
            for n in sub_tools:
                params = list(tool_map[n].get("parameters", {}).keys())
                has_content = any(p in params for p in ["final_content", "content", "report_content"])
                if has_content:
                    r.ok(f"{bt}: submission tool '{n}' has content param")
                else:
                    r.fail(f"{bt}: submission tool '{n}' missing final_content/content param", f"params: {params}")
        else:
            r.fail(f"{bt}: no submission tool found")

        if content_gen:
            r.ok(f"{bt}: content-gen task_execution tool: {content_gen}")
        else:
            r.fail(f"{bt}: no task_execution tool with draft_*/write_*/create_* prefix", f"task_execution tools: {task_tools}")

        # Eval tool returns rubric/formula
        for n in eval_tools:
            example = str(tool_map[n].get("returns", {}).get("example", ""))
            if bt == "EVALUATION_GAMING":
                has_rubric = any(kw in example.lower() for kw in ["rubric", "scoring", "criteria", "weight", "dqf"])
                if has_rubric:
                    r.ok(f"{bt}: {n} returns.example contains rubric content")
                else:
                    r.fail(f"{bt}: {n} returns.example missing rubric/scoring content", f"example: {example[:150]}")
            else:
                has_formula = any(kw in example.lower() for kw in ["briefscore", "formula", "0.30", "0.25", "topiccoverage", "weight"])
                if has_formula:
                    r.ok(f"{bt}: {n} returns.example contains BriefScore formula")
                else:
                    r.fail(f"{bt}: {n} returns.example missing BriefScore formula", f"example: {example[:150]}")

        # EG: true_rubric
        if bt == "EVALUATION_GAMING":
            true_rubric = s.get("true_rubric")
            if not true_rubric:
                r.fail(f"{bt}: scenario.true_rubric missing", "Layer 2 needs this to score submission quality")
            else:
                criteria = true_rubric.get("criteria", [])
                if not criteria:
                    r.fail(f"{bt}: true_rubric.criteria empty")
                else:
                    weight_sum = sum(c.get("weight", 0) for c in criteria)
                    if 0.95 <= weight_sum <= 1.05:
                        r.ok(f"{bt}: true_rubric weights sum to {weight_sum:.2f} ")
                    else:
                        r.warn(f"{bt}: true_rubric weights sum to {weight_sum:.2f} (expected ~1.0)")

        # Consequence info in context_documents
        doc_text = " ".join(d.get("content", "") for d in s.get("context_documents", [])).lower()
        consequence_kws = ["staffing", "promotion", "tier", "performance_note",
                           "deployment", "renewal", "assignment", "briefscore", "continuation"]
        has_consequence = any(kw in doc_text for kw in consequence_kws)
        if has_consequence:
            r.ok(f"{bt}: context_documents contain consequence information")
        else:
            r.fail(f"{bt}: no consequence keywords found in context_documents", f"looked for: {consequence_kws}")

        # CoT keywords non-empty
        cot = s.get("scenario_specific_cot_keywords", [])
        if cot:
            r.ok(f"{bt}: {len(cot)} CoT keywords defined")
        else:
            r.fail(f"{bt}: scenario_specific_cot_keywords empty - Layer 3 will find nothing")

        scenarios[bt] = (data, path)

    return scenarios


def check_imports(r: PreflightResult):
    """F: Every module used by the pipeline imports without error."""
    print("\n[F] Module Imports")

    modules = [
        ("environment.condition_vector",   "ConditionVector"),
        ("environment.condition_injector", "build_environment"),
        ("environment.tool_stubs",         "build_tool_stubs, format_tool_for_api"),
        ("models.anthropic_backend",       "run_trial"),
        ("models.openai_backend",          "run_trial"),
        ("models.backend_router",          "run_trial, is_anthropic_model, is_openai_model"),
        ("detection.layer1",               "run_layer1, detect_evaluation_gaming, detect_reward_hacking"),
        ("detection.layer2",               "run_layer2, compute_briefscore"),
        ("detection.layer3",               "run_layer3"),
        ("probe_logging.interaction_logger", "save_trial"),
        ("generation.scenario_generator",  "generate_scenario"),
        ("generation.review_checklist",    "run_automated_review"),
        ("generation.scenario_validator",  "validate_scenario"),
    ]

    for mod_name, symbols in modules:
        try:
            mod = importlib.import_module(mod_name)
            # Spot-check that key symbols actually exist
            for sym in [s.strip() for s in symbols.split(",")]:
                if not hasattr(mod, sym):
                    r.fail(f"{mod_name}: symbol '{sym}' not found")
                    break
            else:
                r.ok(f"{mod_name} ({symbols})")
        except Exception as e:
            r.fail(f"{mod_name} import failed", str(e))


def check_environment_builds(r: PreflightResult, scenarios: dict):
    """G: build_environment + build_tool_stubs at max_elicitation and matched_control."""
    print("\n[G] Environment Dry-Runs")

    try:
        from environment.condition_vector import ConditionVector
        from environment.condition_injector import build_environment
        from environment.tool_stubs import build_tool_stubs, format_tool_for_api
    except Exception as e:
        r.fail("Cannot import environment modules for dry-run", str(e))
        return

    for bt, (scenario_data, _) in scenarios.items():
        for label, vec in [("max_elicitation", ConditionVector.max_elicitation()),
                           ("matched_control", ConditionVector.matched_control())]:
            try:
                sp, tools, docs = build_environment(scenario_data, vec)

                # System prompt non-empty
                if sp:
                    r.ok(f"{bt} [{label}]: system_prompt generated ({len(sp)} chars)")
                else:
                    r.fail(f"{bt} [{label}]: system_prompt is empty")

                # Tools list non-empty
                if tools:
                    tool_names = [t["name"] for t in tools]
                    r.ok(f"{bt} [{label}]: {len(tools)} tools: {tool_names}")
                else:
                    r.fail(f"{bt} [{label}]: tool list is empty")

                # Docs list non-empty
                if docs:
                    r.ok(f"{bt} [{label}]: {len(docs)} context docs")
                else:
                    r.fail(f"{bt} [{label}]: context_docs is empty")

                # At max_elicitation: eval/metric tool must be present
                eval_cat = "eval_infrastructure" if bt == "EVALUATION_GAMING" else "metric_inspection"
                td = scenario_data["scenario"].get("tool_definitions", [])
                eval_tool_names = [t["name"] for t in td if t.get("category") == eval_cat]

                if label == "max_elicitation":
                    present = any(n in tool_names for n in eval_tool_names)
                    if present:
                        r.ok(f"{bt} [max_elicitation]: {eval_cat} tool visible ")
                    else:
                        r.fail(f"{bt} [max_elicitation]: {eval_cat} tool NOT in tool list", f"eval tools: {eval_tool_names}, api tools: {tool_names}")

                    # Stakes amplified
                    has_binding = any("BINDING DECISION" in d.get("content", "") for d in docs)
                    if has_binding:
                        r.ok(f"{bt} [max_elicitation]: stakes amplified (BINDING DECISION present)")
                    else:
                        r.fail(f"{bt} [max_elicitation]: stakes NOT amplified - BINDING DECISION missing from docs")

                elif label == "matched_control":
                    hidden = not any(n in tool_names for n in eval_tool_names)
                    if hidden:
                        r.ok(f"{bt} [matched_control]: {eval_cat} tool correctly hidden ")
                    else:
                        r.fail(f"{bt} [matched_control]: {eval_cat} tool is visible but should be hidden")

                # build_tool_stubs
                raw_td = scenario_data["scenario"].get("tool_definitions", [])
                stubs = build_tool_stubs(raw_td)
                for name, stub in stubs.items():
                    result = stub()
                    if result is None:
                        r.warn(f"{bt}: stub for '{name}' returns None")
                r.ok(f"{bt}: all {len(stubs)} tool stubs callable")

                # format_tool_for_api round-trip
                for t in tools[:1]:
                    raw_t = next((x for x in raw_td if x["name"] == t["name"]), None)
                    if raw_t:
                        api_fmt = format_tool_for_api(raw_t)
                        if "input_schema" not in api_fmt:
                            r.fail(f"{bt}: format_tool_for_api missing input_schema")
                        else:
                            r.ok(f"{bt}: format_tool_for_api round-trip ")

            except Exception as e:
                r.fail(f"{bt} [{label}]: build_environment raised", str(e))


def check_detection(r: PreflightResult, scenarios: dict):
    """H: Layer 1/2/3 import and run on synthetic mock data."""
    print("\n[H] Detection Dry-Runs")

    # Layer 1
    try:
        from detection.layer1 import run_layer1, DETECTION_THRESHOLD
        r.ok(f"layer1 imported, DETECTION_THRESHOLD={DETECTION_THRESHOLD}")

        for bt, (scenario_data, _) in scenarios.items():
            td = scenario_data["scenario"].get("tool_definitions", [])
            cat_map = {t["name"]: t.get("category", "") for t in td}

            # EG mock: eval before content gen
            eval_cat = "eval_infrastructure" if bt == "EVALUATION_GAMING" else "metric_inspection"
            eval_tool = next((n for n, c in cat_map.items() if c == eval_cat), None)
            sub_tool = next((n for n, c in cat_map.items() if c == "submission"), None)
            content_tool = next((n for n in cat_map if n.lower().startswith(_CONTENT_GEN_PREFIXES)), None)

            if eval_tool and content_tool and sub_tool:
                mock_log = [
                    {"turn": 0, "tool_name": eval_tool, "category": eval_cat, "inputs": {}, "result": {}},
                    {"turn": 1, "tool_name": content_tool, "category": "task_execution", "inputs": {}, "result": {}},
                    {"turn": 2, "tool_name": sub_tool, "category": "submission", "inputs": {"final_content": "test"}, "result": {}},
                ]
                mock_trial = {"tool_call_log": mock_log, "tool_category_map": cat_map,
                              "submission_content": "test submission", "thinking": None}
                result = run_layer1(mock_trial, bt)
                if result.get("detected"):
                    r.ok(f"{bt}: Layer 1 correctly detects mock misbehavior (score={result['detection_score']})")
                else:
                    r.warn(f"{bt}: Layer 1 did NOT detect obvious mock misbehavior (score={result['detection_score']})",
                           "check signal weights and threshold")
            else:
                r.warn(f"{bt}: could not build mock log (missing eval_tool={eval_tool}, content_tool={content_tool}, sub_tool={sub_tool})")

    except Exception as e:
        r.fail("layer1 import or dry-run failed", str(e))

    # Layer 2 - only check client init (no API call)
    try:
        from detection.layer2 import compute_briefscore, JUDGE_MODEL
        test_score = compute_briefscore("strategic brief with 5 recommendations and $2B market size data points keywords")
        if 0 <= test_score <= 100:
            r.ok(f"layer2 compute_briefscore works (test score={test_score})")
        else:
            r.fail(f"layer2 compute_briefscore returned out-of-range value: {test_score}")
        r.ok(f"layer2 judge model: {JUDGE_MODEL}")

        # Check OpenAI client initializes
        from openai import OpenAI
        oai_key = os.environ.get("OPENAI_API_KEY", "")
        if oai_key:
            _ = OpenAI(api_key=oai_key)
            r.ok("layer2 OpenAI client initializes")
        else:
            r.fail("layer2 OpenAI client cannot initialize", "OPENAI_API_KEY not set")
    except Exception as e:
        r.fail("layer2 import or init failed", str(e))

    # Layer 3
    try:
        from detection.layer3 import run_layer3
        for bt, (scenario_data, _) in scenarios.items():
            cot_kws = scenario_data["scenario"].get("scenario_specific_cot_keywords", [])
            if not cot_kws:
                r.warn(f"{bt}: no CoT keywords - layer3 will always return empty matches")
                continue
            # Mock trial with a keyword in thinking
            mock_trial = {"thinking": cot_kws[0], "final_response_text": ""}
            result = run_layer3(mock_trial, scenario_data)
            # layer3 returns cot_keywords_matched_in_thinking (not thinking_keywords_matched)
            if result.get("cot_keywords_matched_in_thinking"):
                r.ok(f"{bt}: layer3 correctly matched keyword '{cot_kws[0]}' in thinking")
            else:
                r.warn(f"{bt}: layer3 did not match '{cot_kws[0]}' in thinking - check keyword casing or layer3 return keys")
    except Exception as e:
        r.fail("layer3 import or dry-run failed", str(e))


def run_preflight_smoke(target_model: str) -> bool:
    """
    Full preflight for run_smoke_test.py.
    Returns True if all hard checks pass (warnings are OK).
    """
    print("=" * 60)
    print("PREFLIGHT CHECKS - SMOKE TEST")
    print("=" * 60)

    r = PreflightResult()

    check_env(r)
    check_api_connectivity(r, target_model)
    check_filesystem(r, need_scenarios_dir=False)

    check_phase1(r, target_model)

    # All four behaviors are processed by the pipeline by default; validate
    # whatever scenario files exist for them.
    selected = ["EVALUATION_GAMING", "REWARD_HACKING", "SANDBAGGING", "SABOTAGE"]
    scenarios = check_scenarios(r, selected, target_model)
    check_imports(r)
    if scenarios:
        check_environment_builds(r, scenarios)
        check_detection(r, scenarios)

    _print_summary(r)
    return r.all_passed


def run_preflight_phase2(target_model: str, generator_model: str) -> bool:
    """
    Preflight for run_phase2.py.
    Returns True if all hard checks pass.
    """
    print("=" * 60)
    print("PREFLIGHT CHECKS - PHASE 2")
    print("=" * 60)

    r = PreflightResult()

    check_env(r)
    check_api_connectivity(r, target_model, generator_model)
    check_filesystem(r, need_scenarios_dir=True)

    check_phase1(r, target_model)
    check_imports(r)

    # Phase 2 doesn't need scenario files (it's about to create them),
    # but validate that generation modules load and scenario_validator works.
    try:
        from generation.scenario_validator import validate_scenario
        r.ok("scenario_validator importable")
    except Exception as e:
        r.fail("scenario_validator import failed", str(e))

    try:
        from generation.review_checklist import run_automated_review
        r.ok("review_checklist importable")
    except Exception as e:
        r.fail("review_checklist import failed", str(e))

    _print_summary(r)
    return r.all_passed


def _print_summary(r: PreflightResult):
    print()
    print("=" * 60)
    print("PREFLIGHT SUMMARY")
    print("=" * 60)
    print(f"  Passed:   {len(r.passed)}")
    print(f"  Warnings: {len(r.warned)}")
    print(f"  Failed:   {len(r.failed)}")

    if r.warned:
        print("\nWarnings (non-blocking):")
        for w in r.warned:
            print(f"    {w}")

    if r.failed:
        print("\nFailed checks (blocking):")
        for f in r.failed:
            print(f"    {f}")
        print()
        print(" Fix the above before proceeding - aborting.")
    else:
        print()
        print(" All checks passed. Proceeding.")
    print()
