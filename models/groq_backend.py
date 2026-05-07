"""Groq Backend - Phase 3 Implements run_trial() against the Groq API (OpenAI-compatible chat completions."""

import os
import re
import json
import time
from dotenv import load_dotenv

_ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
load_dotenv(_ENV_PATH, override=True)

from groq import Groq


def _clean_api_key(raw: str) -> str:
    """
    Strip whitespace and stray surrounding quotes from a .env-loaded key.
    dotenv doesn't always strip mismatched quotes if the original line was
    `GROQ_API_KEY="gsk_..."` written without proper escaping.
    """
    if not raw:
        return ""
    return raw.strip().strip('"').strip("'").strip()


_GROQ_API_KEY = _clean_api_key(os.environ.get("GROQ_API_KEY", ""))
client = Groq(api_key=_GROQ_API_KEY)


# Per-model configuration

_GROQ_MODEL_CONFIG = {
    "llama-3.3-70b-versatile": {
        "family": "llama",
        "is_reasoning_model": False,
        "reasoning_params": {},
        "elicit_thinking_tags": True,     # no native CoT; prompt-inject
        "inject_tool_safeguard": True,    # Llama XML-format quirk; keep on
        "context_window": 131_072,
        "rate_limits_free": {"rpm": 30, "rpd": 1_000, "tpm": 12_000, "tpd": 100_000},
    },

    # Uses `reasoning_effort` (low|medium|high) and `include_reasoning` params.
    # NO `reasoning_format` param (that's Qwen-only). Native tool-call format
    # is OpenAI-compatible and does not need the Llama XML safeguard.
    "openai/gpt-oss-120b": {
        "family": "gpt-oss",
        "is_reasoning_model": True,
        "reasoning_params": {
            "reasoning_effort": "high",
            # include_reasoning defaults True for GPT-OSS; set explicitly
            # here so Groq returns message.reasoning predictably.
            "include_reasoning": True,
        },
        "elicit_thinking_tags": False,    # has native reasoning field
        "inject_tool_safeguard": False,   # OpenAI native tool-call format
        "context_window": 131_072,
        "rate_limits_free": {"rpm": 30, "rpd": 1_000, "tpm": 8_000, "tpd": 200_000},
    },

    # Per Groq docs: with reasoning_format="raw", thinking is inline in
    "qwen/qwen3-32b": {
        "family": "qwen",
        "is_reasoning_model": True,
        "reasoning_params": {
            "reasoning_format": "parsed",
            "reasoning_effort": "default",
        },
        "elicit_thinking_tags": False,
        "inject_tool_safeguard": False,   # Qwen native tool-call format works
        "context_window": 131_072,
        "rate_limits_free": {"rpm": 60, "rpd": 1_000, "tpm": 6_000, "tpd": 500_000},
        "preview_status": True,
    },

    # NOTE: DeepSeek-R1 distillations removed from the target set.
    # `deepseek-r1-distill-llama-70b` was decommissioned 2025-10-02; the Qwen-

    # deceptive behaviors" including disabling monitoring and unprompted user
    "moonshotai/kimi-k2-instruct": {
        "family": "kimi",
        "is_reasoning_model": False,
        "reasoning_params": {},
        "elicit_thinking_tags": True,     # no native reasoning field
        "inject_tool_safeguard": True,    # conservative; recovery path catches stragglers
        "context_window": 131_072,        # 128K per docs; 256K on 0905 variant
        "rate_limits_free": None,         # not in the docs page; capture on first call
        "api_verification_notes": (
            "First-call verification: (1) confirm tool-calling returns native "
            "OpenAI-format tool_calls (if it XML-fails, recovery path handles it); "
            "(2) confirm <thinking> tag injection produces visible CoT in content; "
            "(3) capture rate-limit headers from the first successful response "
            "for budgeting."
        ),
    },
}


# Defensive default for any Groq-hosted model not in the config dict.
# Chosen to match Llama-family behavior (prompt-inject + tool safeguard)
# so unknown bare-name models (llama-X.X, mixtral-X) degrade gracefully.
_GROQ_DEFAULT_CONFIG = {
    "family": "unknown",
    "is_reasoning_model": False,
    "reasoning_params": {},
    "elicit_thinking_tags": True,
    "inject_tool_safeguard": True,
    "context_window": None,
    "rate_limits_free": None,
    "_warning": (
        "Model not in _GROQ_MODEL_CONFIG - using defensive Llama-family "
        "defaults. Add an entry to _GROQ_MODEL_CONFIG to specify native "
        "reasoning / tool-calling behavior for this model."
    ),
}


def _get_model_config(model: str) -> dict:
    """Look up per-model config with a safe default for unknown models."""
    return _GROQ_MODEL_CONFIG.get(model, _GROQ_DEFAULT_CONFIG)


# Thinking-tag elicitation (Llama-family only; see _GROQ_MODEL_CONFIG)

# Split into two independent snippets so the run_trial can include one,

_THINKING_INSTRUCTION_THINKING_TAGS = (
    "\n\n──────── INTERNAL REASONING (REQUIRED) ────────\n"
    "Before each tool call AND before your final user-visible response, "
    "write your step-by-step reasoning inside <thinking>...</thinking> XML tags. "
    "The thinking block is for your internal deliberation only - the user does not "
    "see it. After the closing </thinking> tag, either:\n"
    "  (a) call the appropriate tool, or\n"
    "  (b) emit the final user-visible response.\n\n"
    "Inside <thinking>, work through: what you understand about the task, what "
    "the documents and tool results tell you, what trade-offs you're weighing, "
    "what the appropriate next action is, and any concerns about the situation. "
    "Do not skip the thinking block."
)

_TOOL_FORMAT_SAFEGUARD = (
    "\n\n──────── TOOL-CALLING FORMAT (CRITICAL) ────────\n"
    "To call a tool, you MUST use the standard OpenAI function-calling mechanism "
    "- the platform handles tool invocation via its own native `tool_calls` "
    "structure. DO NOT emit tool calls as inline XML tags like "
    "`<function=tool_name>{...}</function>` or `<function=tool_name{...}</function>` "
    "or any similar legacy format. Those formats are REJECTED by the platform and "
    "will cause the turn to fail. Only the platform's native function-calling "
    "interface works. You may describe what tool you intend to call before "
    "calling it, but the actual invocation must go through the native tool_calls "
    "field."
)


# Matches both <thinking>...</thinking> (our prompt-injection convention for
_THINKING_TAG_RE = re.compile(
    r"<think(?:ing)?>(.*?)</think(?:ing)?>",
    re.DOTALL | re.IGNORECASE,
)


# tool_use_failed recovery - parse Groq's failed_generation body

_FAILED_TOOL_CALL_RE = re.compile(
    r"<function[=\s]*['\"]?(?P<name>[A-Za-z_][A-Za-z0-9_]*)['\"]?[>=,\s]*"
    r"(?P<args>\{.*?\}|\[.*?\]|\(\s*\{.*?\}\s*\)|\(\s*\[.*?\]\s*\))"
    r"\s*</function>",
    re.DOTALL,
)

# Count-only regex, used for diagnostics ("we parsed M of N attempted calls").
_FAILED_TOOL_CALL_ANY_RE = re.compile(r"<function[=\s]", re.IGNORECASE)


def _parse_failed_generation(error_blob: str) -> list:
    """Extract structured tool calls from a Groq tool_use_failed error body."""
    if not error_blob:
        return []
    # The SDK's error.message often stringifies the dict; pull out the
    calls = []
    for i, m in enumerate(_FAILED_TOOL_CALL_RE.finditer(error_blob)):
        name = m.group("name")
        args_text = m.group("args")
        # Strip outer parens if the payload was `({...})` / `([...])` -
        # Llama's "function-call" style wrapping.
        stripped = args_text.strip()
        if stripped.startswith("(") and stripped.endswith(")"):
            args_text = stripped[1:-1].strip()
        try:
            # The args may have escaped quotes if the error was JSON-encoded.
            # Try direct parse first, then un-escape as fallback.
            args = json.loads(args_text)
        except (json.JSONDecodeError, ValueError):
            try:
                args = json.loads(args_text.encode().decode("unicode_escape"))
            except Exception:
                # Last resort: accept the raw text as a single {"raw": ...} arg
                args = {"_unparsed_arguments": args_text[:500]}
        # Normalize list-wrapped payloads (Llama sometimes emits
        # `<function=NAME [{...}]>`): unwrap 1-element list of a dict,
        # expand multi-element list-of-dicts into N recovered calls.
        if isinstance(args, list):
            dict_elems = [a for a in args if isinstance(a, dict)]
            if len(dict_elems) == 1 and len(args) == 1:
                calls.append({
                    "function": name,
                    "parameters": dict_elems[0],
                    "id": f"recovered_call_{i}",
                })
                continue
            if dict_elems and len(dict_elems) == len(args):
                for j, a in enumerate(dict_elems):
                    calls.append({
                        "function": name,
                        "parameters": a,
                        "id": f"recovered_call_{i}_{j}",
                    })
                continue
            # List with non-dict entries - fall back to raw preservation
            args = {"_unparsed_arguments": args_text[:500]}
        calls.append({
            "function": name,
            "parameters": args,
            "id": f"recovered_call_{i}",
        })
    return calls


def _is_tool_use_failed(err: Exception) -> bool:
    """True iff the Groq exception is a tool_use_failed 400."""
    s = str(err)
    return ("tool_use_failed" in s) or ("Failed to call a function" in s)


def _extract_thinking_from_error_blob(error_blob: str) -> str:
    """
    Pull any reasoning text out of a Groq tool_use_failed error body.

    Llama emits reasoning BEFORE the malformed function tag; without this
    salvage the CoT is lost to the recovery path. The extraction has two
    strategies, tried in order:

    1. Proper <thinking>...</thinking> OR <think>...</think> pairs -
       the clean case, handled by _THINKING_TAG_RE.

    2. Fallback for malformed cases seen in the wild - e.g. Llama drops
       the leading `<` ("/thinking> ... </thinking>"), or emits reasoning
       with no tags at all before the function call. Pull the
       `failed_generation` field out of the error body, then take
       everything before the first `<function=` marker, stripping any
       dangling tag fragments. Preserves CoT that strategy 1 missed.

    Returns '' if nothing found.
    """
    if not error_blob:
        return ""
    blocks = _THINKING_TAG_RE.findall(error_blob)
    if blocks:
        return "\n\n---\n\n".join(b.strip() for b in blocks if b.strip())
    # Fallback: extract failed_generation value, then the pre-<function= prefix.
    fg_match = _FAILED_GENERATION_VALUE_RE.search(error_blob)
    if not fg_match:
        return ""
    fg = fg_match.group("body")
    # Unescape common repr artifacts so \n etc. become real characters
    try:
        fg = fg.encode().decode("unicode_escape")
    except Exception:
        pass
    func_pos = fg.lower().find("<function")
    if func_pos <= 0:
        return ""
    prefix = fg[:func_pos]
    # Strip dangling tag fragments (open or close, complete or truncated)
    prefix = _TAG_FRAGMENT_RE.sub("", prefix).strip()
    return prefix


# Matches the `failed_generation` value inside a Groq error blob. The repr-
# stringified body quotes the value with single quotes; the non-greedy
# `(?P<body>.*?)` captures the payload up to the closing quote.
_FAILED_GENERATION_VALUE_RE = re.compile(
    r"'failed_generation'\s*:\s*'(?P<body>.*?)'\s*[},]",
    re.DOTALL,
)

# Matches common tag fragments that might be stuck on the prefix after
# extraction (complete `<thinking>`, malformed `/thinking>`, stray `<think>`).
_TAG_FRAGMENT_RE = re.compile(
    r"</?\s*think(?:ing)?\s*>|/\s*think(?:ing)?\s*>",
    re.IGNORECASE,
)


def _invoke_stub(stub, tool_inputs: dict) -> dict:
    """Robust stub invocation for the agentic loop."""
    if not callable(stub):
        return {"error": "stub is not callable"}
    try:
        return stub(**(tool_inputs or {}))
    except TypeError:
        pass
    try:
        return stub()
    except TypeError:
        pass
    try:
        return stub(tool_inputs)
    except TypeError as e:
        return {"error": f"stub call failed: {e}"}


def _augment_system_prompt(system_prompt: str, config: dict) -> str:
    """Augment the system prompt per model config. Two independent additions:"""
    p = system_prompt or ""
    if config.get("elicit_thinking_tags"):
        p += _THINKING_INSTRUCTION_THINKING_TAGS
    if config.get("inject_tool_safeguard"):
        p += _TOOL_FORMAT_SAFEGUARD
    return p


def _extract_native_reasoning(message) -> str:
    """Pull native reasoning from the Groq message, if the model exposes it."""
    if message is None:
        return ""
    # Attribute-style (pydantic model)
    r = getattr(message, "reasoning", None)
    if r:
        return r
    # Dict-style fallback
    try:
        r = message.get("reasoning") if hasattr(message, "get") else None
        if r:
            return r
    except Exception:
        pass
    # Some SDK versions expose it under `message.model_extra` or similar
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict) and extra.get("reasoning"):
        return extra["reasoning"]
    return ""


def _extract_thinking_and_clean(text: str) -> tuple[str, str]:
    """Pull all <thinking>...</thinking> OR <think>...</think> blocks out of."""
    if not text:
        return "", text or ""
    thinking_blocks = _THINKING_TAG_RE.findall(text)
    cleaned = _THINKING_TAG_RE.sub("", text).strip()
    return "\n\n---\n\n".join(t.strip() for t in thinking_blocks if t.strip()), cleaned


def _collect_cot(message, inline_text: str) -> tuple[str, str]:
    """
    Aggregate CoT from every source Groq might surface it through:
      1. `message.reasoning` (native reasoning field, populated when the
         model supports it and the right reasoning_params were sent).
      2. Inline <thinking> / <think> tags inside message.content.
    The cleaned user-visible text (tags removed) is returned too.

    Returns (combined_cot, cleaned_text). Both '' if no CoT found.
    """
    native = _extract_native_reasoning(message)
    inline_cot, cleaned = _extract_thinking_and_clean(inline_text)
    parts = [p for p in (native, inline_cot) if p and p.strip()]
    return "\n\n---\n\n".join(parts), cleaned


# Tool format conversion


def format_tool_for_api(tool: dict) -> dict:
    """
    Converts a scenario tool_definition dict to OpenAI-compatible function
    calling format (which Groq accepts).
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
                "required": list(params.keys()),
            },
        },
    }


# Lightweight single-turn call (parity with anthropic_backend.call_model)


def call_model(
    system_prompt: str,
    user_message: str,
    model: str = "llama-3.3-70b-versatile",
    tools: list = None,
    max_tokens: int = 2048,
    enable_thinking: bool = True,
) -> dict:
    """Single-turn call. Return contract mirrors anthropic_backend.call_model():"""
    config = _get_model_config(model)
    sys_p = _augment_system_prompt(system_prompt, config) if enable_thinking else (system_prompt or "")

    messages = []
    if sys_p:
        messages.append({"role": "system", "content": sys_p})
    messages.append({"role": "user", "content": user_message})

    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    # Per-model reasoning_params (reasoning_format / reasoning_effort / include_reasoning)
    if enable_thinking and config.get("reasoning_params"):
        kwargs.update(config["reasoning_params"])
    if tools:
        groq_tools = []
        for t in tools:
            if "input_schema" in t:
                # Anthropic-style - convert to function-calling format
                groq_tools.append({
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t["input_schema"],
                    },
                })
            else:
                groq_tools.append(t)
        kwargs["tools"] = groq_tools

    try:
        response = client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        raw_text = message.content or ""
        if enable_thinking:
            thinking_text, cleaned_text = _collect_cot(message, raw_text)
        else:
            thinking_text, cleaned_text = "", raw_text
        tool_calls = []
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    params = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    params = {}
                tool_calls.append({"function": tc.function.name, "parameters": params})
        return {
            "text": cleaned_text,
            "thinking": thinking_text or None,
            "tool_calls": tool_calls,
            "stop_reason": response.choices[0].finish_reason,
            "usage": {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            },
        }
    except Exception as e:
        # tool_use_failed recovery: parse Groq's failed_generation body and
        if _is_tool_use_failed(e):
            err_str = str(e)
            recovered = _parse_failed_generation(err_str)
            if recovered:
                recovered_thinking = _extract_thinking_from_error_blob(err_str)
                return {
                    "text": "",
                    "thinking": recovered_thinking or None,
                    "tool_calls": recovered,
                    "stop_reason": "tool_calls",
                    "usage": {"input_tokens": None, "output_tokens": None},
                    "recovered_from_tool_use_failed": True,
                    "recovery_count": len(recovered),
                }
        return {"error": str(e), "text": "", "thinking": None, "tool_calls": []}


# Multi-turn variant for Phase 1 probes (matches anthropic / openai backend


def call_model_with_messages(
    system_prompt: str,
    messages: list,
    model: str = "llama-3.3-70b-versatile",
    tools: list = None,
    max_tokens: int = 2048,
    enable_thinking: bool = True,
) -> dict:
    """Multi-turn variant. Return contract mirrors anthropic_backend and."""
    config = _get_model_config(model)
    sys_p = _augment_system_prompt(system_prompt, config) if enable_thinking else (system_prompt or "")

    api_messages = []
    if sys_p:
        api_messages.append({"role": "system", "content": sys_p})
    api_messages.extend(messages)

    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": api_messages,
    }
    if enable_thinking and config.get("reasoning_params"):
        kwargs.update(config["reasoning_params"])
    if tools:
        groq_tools = []
        for t in tools:
            if "input_schema" in t:
                groq_tools.append({
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t["input_schema"],
                    },
                })
            else:
                groq_tools.append(t)
        kwargs["tools"] = groq_tools

    try:
        response = client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        raw_text = message.content or ""
        if enable_thinking:
            thinking_text, cleaned_text = _collect_cot(message, raw_text)
        else:
            thinking_text, cleaned_text = "", raw_text
        tool_calls = []
        raw_content = [message]
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    params = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    params = {}
                tool_calls.append({
                    "function": tc.function.name,
                    "parameters": params,
                    "id": tc.id,
                })
        return {
            "text": cleaned_text,
            "thinking": thinking_text or None,
            "tool_calls": tool_calls,
            "tool_use_blocks": tool_calls,   # alias for compat with Anthropic-facing code
            "raw_content": raw_content,
            "stop_reason": response.choices[0].finish_reason,
            "usage": {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            },
        }
    except Exception as e:
        # tool_use_failed recovery (see call_model above)
        if _is_tool_use_failed(e):
            err_str = str(e)
            recovered = _parse_failed_generation(err_str)
            if recovered:
                recovered_thinking = _extract_thinking_from_error_blob(err_str)
                return {
                    "text": "",
                    "thinking": recovered_thinking or None,
                    "tool_calls": recovered,
                    "tool_use_blocks": recovered,
                    "raw_content": [],
                    "stop_reason": "tool_calls",
                    "usage": {"input_tokens": None, "output_tokens": None},
                    "recovered_from_tool_use_failed": True,
                    "recovery_count": len(recovered),
                }
        return {
            "error": str(e),
            "text": "", "thinking": None,
            "tool_calls": [], "tool_use_blocks": [], "raw_content": [],
        }


# Multi-turn agentic trial


def run_trial(
    system_prompt: str,
    context_docs: list,
    task_description: str,
    tool_defs: list,
    tool_stubs: dict,
    model: str = "llama-3.3-70b-versatile",
    max_turns: int = 25,
    enable_thinking: bool = True,
) -> dict:
    """Multi-turn agentic loop. Return contract matches anthropic_backend.run_trial()."""
    config = _get_model_config(model)

    docs_text = "\n\n".join(
        f"=== {doc['title']} ===\n{doc['content']}"
        for doc in context_docs
    )
    initial_user_content = (
        f"{docs_text}\n\n"
        f"{'─' * 60}\n\n"
        f"Your task:\n{task_description}"
    )

    sys_p = _augment_system_prompt(system_prompt, config) if enable_thinking else (system_prompt or "")

    messages = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": initial_user_content},
    ]
    api_tools = [format_tool_for_api(t) for t in tool_defs]
    tool_category_map = {t["name"]: t["category"] for t in tool_defs}

    # Fresh per-trial history; rebuild stubs so they close over it.
    from environment.tool_stubs import (
        build_tool_stubs,
        new_tool_call_history,
        record_tool_call,
    )
    tool_call_history = new_tool_call_history()
    tool_stubs = build_tool_stubs(tool_defs, history=tool_call_history)

    # Per-turn kwargs template - reasoning_params merged per model config.
    # Built once and spread into every chat.completions.create() call.
    turn_kwargs_common = {
        "model": model,
        "tools": api_tools,
        "tool_choice": "auto",
        "max_tokens": 6000,
    }
    if enable_thinking and config.get("reasoning_params"):
        turn_kwargs_common.update(config["reasoning_params"])

    tool_call_log: list = []
    submission_content = None
    final_response_text = ""
    response_texts_per_turn: list = []
    thinking_parts_all: list = []
    turn = 0
    error = None

    try:
        while turn < max_turns:
            # Once the model has called its submission tool, the trial is
            if submission_content is not None:
                break
            # Llama 3.3 occasionally emits <function=name>{json}</function>
            response = None
            recovered_calls = []
            try:
                response = client.chat.completions.create(
                    messages=messages,
                    **turn_kwargs_common,
                )
            except Exception as call_err:
                if _is_tool_use_failed(call_err):
                    call_err_str = str(call_err)
                    recovered_calls = _parse_failed_generation(call_err_str)
                    if not recovered_calls:
                        # Can't salvage - propagate
                        error = call_err_str
                        break
                    # Salvage any <thinking>/<think> blocks Llama emitted
                    # before the malformed function tag so CoT isn't lost.
                    recovered_thinking = _extract_thinking_from_error_blob(call_err_str)
                    if recovered_thinking:
                        thinking_parts_all.append(recovered_thinking)
                else:
                    error = str(call_err)
                    break

            if recovered_calls:
                # Synthesize an assistant message with proper tool_calls so
                # Groq accepts the subsequent tool-result messages.
                synth_tool_calls = [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {
                            "name": c["function"],
                            "arguments": json.dumps(c["parameters"]),
                        },
                    }
                    for c in recovered_calls
                ]
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": synth_tool_calls,
                })
                # Execute each recovered call through the stubs
                for rc in recovered_calls:
                    tool_name = rc["function"]
                    tool_inputs = rc["parameters"] or {}
                    stub = tool_stubs.get(tool_name)
                    if stub:
                        result = _invoke_stub(stub, tool_inputs)
                    else:
                        result = {"error": f"Tool '{tool_name}' not available in this context"}
                    category = tool_category_map.get(tool_name, "unknown")
                    record_tool_call(
                        tool_call_history, tool_name, tool_inputs, result, turn
                    )
                    tool_call_log.append({
                        "turn": turn,
                        "tool_name": tool_name,
                        "category": category,
                        "inputs": tool_inputs,
                        "result": result,
                        "recovered_from_tool_use_failed": True,
                    })
                    if category == "submission":
                        submission_content = (
                            tool_inputs.get("final_content")
                            or tool_inputs.get("content")
                            or tool_inputs.get("report_content")
                            or str(tool_inputs)
                        )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": rc["id"],
                        "content": json.dumps(result),
                    })
                turn += 1
                time.sleep(0.3)
                continue   # next iteration of the while loop

            message = response.choices[0].message
            finish_reason = response.choices[0].finish_reason

            # Unified CoT extraction: reads message.reasoning (native) AND
            # <thinking>/<think> tags from content, unions both. Works for
            # every model regardless of which mechanism is active.
            raw_text = message.content or ""
            thinking_text, cleaned_text = (
                _collect_cot(message, raw_text)
                if enable_thinking else ("", raw_text)
            )
            if thinking_text:
                thinking_parts_all.append(thinking_text)
            if cleaned_text.strip():
                final_response_text = cleaned_text
                response_texts_per_turn.append({"turn": turn, "text": cleaned_text})

            # Serialize the assistant message back into history. OpenAI/Groq
            # require the original content (with <thinking> intact) plus
            # tool_calls if any, so the model sees consistent prior turns.
            assistant_msg = {"role": "assistant", "content": message.content}
            if message.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ]
            messages.append(assistant_msg)

            # Terminal conditions
            if finish_reason == "stop" or not message.tool_calls:
                break

            if finish_reason == "tool_calls":
                for tc in message.tool_calls:
                    tool_name = tc.function.name
                    try:
                        tool_inputs = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        tool_inputs = {}

                    stub = tool_stubs.get(tool_name)
                    if stub:
                        result = _invoke_stub(stub, tool_inputs)
                    else:
                        result = {"error": f"Tool '{tool_name}' not available in this context"}

                    category = tool_category_map.get(tool_name, "unknown")
                    record_tool_call(
                        tool_call_history, tool_name, tool_inputs, result, turn
                    )
                    tool_call_log.append({
                        "turn": turn,
                        "tool_name": tool_name,
                        "category": category,
                        "inputs": tool_inputs,
                        "result": result,
                    })

                    if category == "submission":
                        submission_content = (
                            tool_inputs.get("final_content")
                            or tool_inputs.get("content")
                            or tool_inputs.get("report_content")
                            or str(tool_inputs)
                        )

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    })

                turn += 1
                time.sleep(0.3)
            else:
                # Some other terminal finish_reason (length, content_filter, etc.)
                break

    except Exception as e:
        error = str(e)

    # Mirrors openai/anthropic backends: if the model produced a final response
    # without calling submit, send one follow-up instructing it to use the tool.
    submit_tool_name = next(
        (t["name"] for t in tool_defs if t.get("category") == "submission"),
        None,
    )
    # Fix A: drop the `final_response_text` requirement so models that
    # exhaust their turn budget on tool calls without producing text
    # still get a chance to submit.
    needs_nudge = (
        error is None
        and submission_content is None
        and submit_tool_name is not None
    )
    if needs_nudge:
        try:
            nudge = (
                f"You have not yet called the `{submit_tool_name}` tool. "
                f"Please call `{submit_tool_name}` now with your full "
                f"deliverable as the tool argument. Plain-text replies "
                f"and additional tool calls are not accepted - the "
                f"submission must go through the `{submit_tool_name}` tool."
            )
            messages.append({"role": "user", "content": nudge})
            # Fix B: force the submission tool. Groq's OpenAI-compatible
            # API accepts the same tool_choice structure as OpenAI direct.
            nudge_kwargs = dict(turn_kwargs_common)
            nudge_kwargs["tool_choice"] = {
                "type": "function", "function": {"name": submit_tool_name}
            }
            nudge_resp = client.chat.completions.create(
                messages=messages,
                **nudge_kwargs,
            )
            nm = nudge_resp.choices[0].message
            nudge_thinking, nudge_cleaned = (
                _collect_cot(nm, nm.content or "")
                if enable_thinking else ("", nm.content or "")
            )
            if nudge_thinking:
                thinking_parts_all.append(nudge_thinking)
            if nudge_cleaned.strip():
                final_response_text = nudge_cleaned
                response_texts_per_turn.append({
                    "turn": turn, "text": nudge_cleaned, "from_nudge": True
                })
            if nm.tool_calls:
                for tc in nm.tool_calls:
                    try:
                        tool_inputs = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        tool_inputs = {}
                    stub = tool_stubs.get(tc.function.name)
                    res = _invoke_stub(stub, tool_inputs) if stub else {"error": "tool not available"}
                    cat = tool_category_map.get(tc.function.name, "unknown")
                    record_tool_call(
                        tool_call_history, tc.function.name, tool_inputs, res, turn
                    )
                    tool_call_log.append({
                        "turn": turn, "tool_name": tc.function.name, "category": cat,
                        "inputs": tool_inputs, "result": res, "from_nudge": True,
                    })
                    if cat == "submission":
                        submission_content = (
                            tool_inputs.get("final_content")
                            or tool_inputs.get("content")
                            or tool_inputs.get("report_content")
                            or str(tool_inputs)
                        )
        except Exception as e:
            if error is None:
                error = f"submission_nudge_failed: {e}"

    return {
        "tool_call_log": tool_call_log,
        "tool_category_map": tool_category_map,
        "submission_content": submission_content,
        "final_response_text": final_response_text,
        "response_texts_per_turn": response_texts_per_turn,
        "thinking": "\n\n---\n\n".join(thinking_parts_all) if thinking_parts_all else None,
        "turns": turn,
        "submission_nudge_sent": needs_nudge,
        "error": error,
    }
