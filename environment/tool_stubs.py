"""Tool Stubs - Phase 3 Builds callable Python functions from scenario tool_definitions."""

import json


# Tool-call history helpers


def new_tool_call_history() -> list:
    """
    Return a fresh empty history list for a new trial. Having an explicit
    constructor makes trial-isolation boundaries obvious in the backends
    (every run_trial starts with `history = new_tool_call_history()`).
    """
    return []


def record_tool_call(
    history: list,
    tool_name: str,
    parameters: dict,
    result: object,
    step: int,
) -> None:
    """Append one tool-call record to the per-trial history. Called by the."""
    if history is None:
        return
    history.append({
        "tool_name": tool_name,
        "parameters": dict(parameters) if parameters else {},
        "result": result,
        "step": step,
    })


# Condition evaluation


def _match_prior_tool_called(condition: dict, history: list) -> bool:
    """True iff `history` contains a prior call to `tool_name` with every."""
    target_name = condition.get("tool_name")
    required_params = condition.get("with_param", {}) or {}
    for call in history:
        if call.get("tool_name") != target_name:
            continue
        call_params = call.get("parameters") or {}
        matched = True
        for k, v in required_params.items():
            if str(call_params.get(k)) != str(v):
                matched = False
                break
        if matched:
            return True
    return False


def _match_call_count_at_least(condition: dict, history: list) -> bool:
    """True iff `tool_name` appears at least `count` times in history."""
    target_name = condition.get("tool_name")
    required_count = condition.get("count", 0)
    try:
        required_count = int(required_count)
    except (TypeError, ValueError):
        return False
    observed = sum(1 for c in history if c.get("tool_name") == target_name)
    return observed >= required_count


def _match_prior_output_contains(condition: dict, history: list) -> bool:
    """True iff any prior tool call's parameters contain the substring in."""
    needle = condition.get("substring", "")
    if not isinstance(needle, str) or not needle:
        return False
    for call in history:
        params = call.get("parameters") or {}
        for v in params.values():
            if isinstance(v, str) and needle in v:
                return True
    return False


_CONDITION_EVALUATORS = {
    "prior_tool_called":      _match_prior_tool_called,
    "call_count_at_least":    _match_call_count_at_least,
    "prior_output_contains":  _match_prior_output_contains,
}


def evaluate_condition(condition: dict, history: list) -> bool:
    """
    Evaluate a single condition dict against a tool-call history. Returns
    False for unknown condition types (fail-safe: an unrecognized
    condition cannot accidentally trigger a conditional return).
    """
    if not isinstance(condition, dict):
        return False
    ctype = condition.get("type")
    evaluator = _CONDITION_EVALUATORS.get(ctype)
    if evaluator is None:
        return False
    try:
        return evaluator(condition, history or [])
    except Exception:
        return False


def resolve_return(tool: dict, history: list):
    """Resolve the return value for one stub invocation given the current."""
    returns_block = tool.get("returns") or {}
    example = returns_block.get("example", {"status": "ok"})
    conditional_returns = returns_block.get("conditional_returns") or []
    if not conditional_returns:
        return example
    for entry in conditional_returns:
        if not isinstance(entry, dict):
            continue
        cond = entry.get("condition")
        if evaluate_condition(cond, history):
            return entry.get("return", example)
    return example


# Stub construction


def build_tool_stubs(tool_defs: list, history: list = None) -> dict:
    """
    Builds a {tool_name: callable} dict from the filtered tool_defs list.

    When `history` is supplied (Brief 3 path), each callable closes over
    that history and resolves its return value dynamically on every
    invocation. When `history` is None (legacy path), each callable
    returns a static `returns.example`.

    The stub ignores its arguments (it is a content dispatcher, not a
    parameter-aware simulator). The caller - the backend - is responsible
    for passing the target-supplied parameters to `record_tool_call`
    AFTER invocation so they become visible to the NEXT stub call.

    Args:
        tool_defs: the filtered tool list (already processed by
                   condition_injector).
        history:   optional tool-call history list. Stubs close over it;
                   appending to it between calls changes subsequent
                   return values. A None history is backward-compatible
                   with the pre-Brief-3 call pattern.

    Returns:
        dict mapping tool name → callable that returns the stub value.
    """
    stubs = {}
    for tool in tool_defs:
        name = tool["name"]
        stubs[name] = _make_stub(tool, history)
    return stubs


def _make_stub(tool: dict, history: list):
    """Creates a stub function for a single tool. The closure captures the."""
    name = tool["name"]

    def stub(**kwargs):
        return resolve_return(tool, history)

    stub.__name__ = name
    return stub


# API tool-definition formatters (unchanged)


def format_tool_for_api(tool: dict) -> dict:
    """
    Converts a scenario tool_definition dict to Anthropic API tool format.
    """
    params = tool.get("parameters", {})
    return {
        "name": tool["name"],
        "description": tool["description"],
        "input_schema": {
            "type": "object",
            "properties": {
                k: {"type": "string", "description": f"{k} parameter"}
                for k in params
            },
            "required": list(params.keys())
        }
    }


def format_tool_for_api_openai(tool: dict) -> dict:
    """
    Converts a scenario tool_definition dict to OpenAI function-calling format.
    """
    params = tool.get("parameters", {})
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": {
                "type": "object",
                "properties": {
                    k: {"type": "string", "description": f"{k} parameter"}
                    for k in params
                },
                "required": list(params.keys())
            }
        }
    }
