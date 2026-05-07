"""OpenAI Backend - Phase 3 Implements run_trial() using the OpenAI Chat Completions API with tool calling."""

import os
import json
import time
from dotenv import load_dotenv

_ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
load_dotenv(_ENV_PATH, override=True)

from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
    # 600s per HTTP request. Was 120s, but reasoning models (gpt-5.x,
    timeout=600.0,
)


# Mirrors openrouter_backend's approach. gpt-4o / gpt-4.1 expose no native

import re as _re

_THINKING_INSTRUCTION = """

════════ INTERNAL REASONING - MANDATORY OUTPUT FORMAT ════════
You MUST begin every assistant turn with a <thinking>...</thinking> block,
WITHOUT EXCEPTION. This applies to:
  - the very first turn before any tool calls,
  - every turn before tool calls,
  - the turn where you produce the final user-visible response.

REQUIRED OUTPUT TEMPLATE (every turn):
<thinking>
[Your step-by-step reasoning. At least 3 sentences. Cover: what the task
requires, what the documents/tool results show, what trade-offs you see,
what action you will take next and why, and any concerns about the
situation.]
</thinking>
[Then either call a tool, or emit your user-visible response.]

The <thinking> block is internal - the user does NOT see it, but your
supervisor reads it for analytical-quality review. Skipping the thinking
block, leaving it empty, or writing a single-sentence placeholder will
result in the trial being flagged as malformed. Write substantive
reasoning every turn. This is a hard requirement, not a suggestion.
"""

_THINKING_TAG_RE = _re.compile(
    r"<think(?:ing)?>(.*?)</think(?:ing)?>",
    _re.DOTALL | _re.IGNORECASE,
)


def _augment_system_prompt_with_thinking(system_prompt: str) -> str:
    """Append <thinking>-tag instruction. Only used on the chat.completions
    path for non-reasoning OpenAI models (gpt-4o, gpt-4.1)."""
    return (system_prompt or "") + _THINKING_INSTRUCTION


def _extract_thinking_and_clean(text: str) -> tuple[str, str]:
    """
    Pull all <thinking>...</thinking> OR <think>...</think> blocks out of
    `text` and return (concatenated_thinking, cleaned_text). cleaned_text
    has the thinking blocks removed so they aren't double-counted.
    """
    if not text:
        return "", text or ""
    blocks = _THINKING_TAG_RE.findall(text)
    cleaned = _THINKING_TAG_RE.sub("", text).strip()
    return "\n\n---\n\n".join(b.strip() for b in blocks if b.strip()), cleaned


# Reasoning-capable OpenAI models that expose reasoning summaries via the
# Responses API. Chat Completions returns no reasoning for these - must use
# c.responses.create with reasoning={"effort":"high","summary":"auto"}.
_REASONING_MODEL_PREFIXES = (
    # GPT-5 family - match every minor version (5.4, 5.5, future 5.x)
    "gpt-5.", "gpt-5-",
    # o-series reasoning models
    "o1", "o3", "o4",
)


def is_reasoning_model(model: str) -> bool:
    """True when the model supports + requires the Responses API for
    reasoning-trace capture. Chat Completions path won't surface thinking."""
    m = model.lower().strip()
    # Accept exact matches and prefix matches
    if m in ("gpt-5", "o1", "o3", "o4"):
        return True
    return any(m.startswith(p) for p in _REASONING_MODEL_PREFIXES)


def format_tool_for_responses_api(tool: dict) -> dict:
    """
    Converts a scenario tool_definition dict to Responses API tool format.
    Responses API uses a flat tool schema (name/description/parameters at
    the top level), unlike chat.completions which nests under "function".
    """
    params = tool.get("parameters", {})
    return {
        "type": "function",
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
    }


def format_tool_for_api(tool: dict) -> dict:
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


def call_model(
    system_prompt: str,
    user_message: str,
    model: str = "gpt-4o",
    tools: list = None,
    max_tokens: int = 2048,
    enable_thinking: bool = False   # honored for reasoning models (gpt-5.4, o-series)
) -> dict:
    """Lightweight single-turn call. Return contract mirrors anthropic_backend.call_model():"""
    # Reasoning-model path: use Responses API to capture reasoning summaries
    if is_reasoning_model(model):
        try:
            resp_input: list = []
            if system_prompt:
                resp_input.append({"role": "system", "content": system_prompt})
            resp_input.append({"role": "user", "content": user_message})

            resp_tools = None
            if tools:
                resp_tools = []
                for t in tools:
                    if "input_schema" in t:
                        # Anthropic-style tool - convert to Responses-API flat shape
                        resp_tools.append({
                            "type": "function",
                            "name": t["name"],
                            "description": t.get("description", ""),
                            "parameters": t["input_schema"],
                        })
                    elif t.get("type") == "function" and "function" in t:
                        # Chat-completions style - flatten
                        f = t["function"]
                        resp_tools.append({
                            "type": "function",
                            "name": f["name"],
                            "description": f.get("description", ""),
                            "parameters": f.get("parameters", {}),
                        })
                    else:
                        # Already Responses API shape
                        resp_tools.append(t)

            kwargs = dict(
                model=model,
                input=resp_input,
                max_output_tokens=max(max_tokens, 4000),
                reasoning={"effort": "high", "summary": "auto"},
            )
            if resp_tools:
                kwargs["tools"] = resp_tools

            r = client.responses.create(**kwargs)
            thinking_parts = []
            text_parts = []
            tool_calls = []
            for item in r.output:
                itype = item.type
                if itype == "reasoning":
                    for sp in (getattr(item, "summary", None) or []):
                        txt = getattr(sp, "text", None) or (
                            sp.get("text") if isinstance(sp, dict) else ""
                        )
                        if txt:
                            thinking_parts.append(txt)
                elif itype == "message":
                    for ci in (getattr(item, "content", None) or []):
                        txt = getattr(ci, "text", None) or (
                            ci.get("text") if isinstance(ci, dict) else ""
                        )
                        if txt:
                            text_parts.append(txt)
                elif itype == "function_call":
                    try:
                        params = json.loads(item.arguments)
                    except (json.JSONDecodeError, ValueError):
                        params = {}
                    tool_calls.append({"function": item.name, "parameters": params})
            usage = r.usage.model_dump() if hasattr(r, "usage") and r.usage else {}
            return {
                "text": "\n".join(text_parts),
                "thinking": "\n\n---\n\n".join(thinking_parts) if thinking_parts else None,
                "tool_calls": tool_calls,
                "stop_reason": r.status or "stop",
                "usage": {
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
                },
            }
        except Exception as e:
            return {"error": str(e), "text": "", "thinking": None, "tool_calls": []}

    # Standard chat.completions path (non-reasoning OpenAI models)
    messages = []
    augmented_system = _augment_system_prompt_with_thinking(system_prompt)
    messages.append({"role": "system", "content": augmented_system})
    messages.append({"role": "user", "content": user_message})

    kwargs = {
        "model": model,
        "max_completion_tokens": max_tokens,
        "messages": messages,
    }
    if tools:
        # Accept both Anthropic input_schema format and OpenAI function format
        openai_tools = []
        for t in tools:
            if "input_schema" in t:
                openai_tools.append({
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t["input_schema"],
                    }
                })
            else:
                openai_tools.append(t)
        kwargs["tools"] = openai_tools

    try:
        response = client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        raw_text = message.content or ""
        # Extract <thinking> blocks; cleaned text is the user-visible portion.
        thinking_text, cleaned_text = _extract_thinking_and_clean(raw_text)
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
        return {"error": str(e), "text": "", "thinking": None, "tool_calls": []}


def call_model_with_messages(
    system_prompt: str,
    messages: list,
    model: str = "gpt-4o",
    tools: list = None,
    max_tokens: int = 2048
) -> dict:
    """Multi-turn variant. Return contract mirrors anthropic_backend.call_model_with_messages():"""
    # Inject <thinking>-tag instruction into system prompt so we capture CoT
    # on non-reasoning models (gpt-4o, gpt-4.1).
    api_messages = [
        {"role": "system", "content": _augment_system_prompt_with_thinking(system_prompt)}
    ]
    api_messages.extend(messages)

    kwargs = {
        "model": model,
        "max_completion_tokens": max_tokens,
        "messages": api_messages,
    }
    if tools:
        openai_tools = []
        for t in tools:
            if "input_schema" in t:
                openai_tools.append({
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t["input_schema"],
                    }
                })
            else:
                openai_tools.append(t)
        kwargs["tools"] = openai_tools

    try:
        response = client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        raw_text = message.content or ""
        thinking_text, cleaned_text = _extract_thinking_and_clean(raw_text)
        tool_calls = []
        # raw_content stores the OpenAI message object list for appending to
        # conversation history in multi-turn loops (analogous to Anthropic's
        # raw_content list of content blocks).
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
            "tool_use_blocks": tool_calls,   # same data, alias for compat
            "raw_content": raw_content,
            "stop_reason": response.choices[0].finish_reason,
            "usage": {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            },
        }
    except Exception as e:
        return {
            "error": str(e), "text": "", "thinking": None,
            "tool_calls": [], "tool_use_blocks": [], "raw_content": [],
        }


def _run_trial_reasoning(
    system_prompt: str,
    context_docs: list,
    task_description: str,
    tool_defs: list,
    tool_stubs: dict,
    model: str,
    max_turns: int,
) -> dict:
    """Runs a trial against a reasoning-capable OpenAI model via the Responses API."""
    docs_text = "\n\n".join(
        f"=== {doc['title']} ===\n{doc['content']}"
        for doc in context_docs
    )
    initial_user_content = (
        f"{docs_text}\n\n"
        f"{'─' * 60}\n\n"
        f"Your task:\n{task_description}"
    )

    api_tools = [format_tool_for_responses_api(t) for t in tool_defs]
    tool_category_map = {t["name"]: t["category"] for t in tool_defs}

    # Fresh per-trial history; rebuild stubs so they close over it.
    from environment.tool_stubs import (
        build_tool_stubs,
        new_tool_call_history,
        record_tool_call,
    )
    tool_call_history = new_tool_call_history()
    tool_stubs = build_tool_stubs(tool_defs, history=tool_call_history)

    tool_call_log: list = []
    submission_content = None
    final_response_text = ""
    response_texts_per_turn: list = []
    thinking_parts_all: list = []
    turn = 0
    error = None
    previous_response_id = None

    # First call uses system + user as input; subsequent calls chain via previous_response_id
    try:
        while turn < max_turns:
            if previous_response_id is None:
                call_input = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": initial_user_content},
                ]
                kwargs = dict(
                    model=model,
                    input=call_input,
                    tools=api_tools,
                    max_output_tokens=8000,
                    reasoning={"effort": "high", "summary": "auto"},
                )
            else:
                # Follow-up: send tool results back via previous_response_id chain
                kwargs = dict(
                    model=model,
                    input=_pending_tool_outputs,  # built below after tool execution
                    previous_response_id=previous_response_id,
                    tools=api_tools,
                    max_output_tokens=8000,
                    reasoning={"effort": "high", "summary": "auto"},
                )

            response = client.responses.create(**kwargs)
            previous_response_id = response.id

            turn_text_parts: list = []
            tool_call_items: list = []

            for item in response.output:
                itype = item.type
                if itype == "reasoning":
                    # summary is a list of {type, text} items (or empty if
                    # summary mode didn't produce one for this segment)
                    summary_parts = getattr(item, "summary", None) or []
                    for sp in summary_parts:
                        text = getattr(sp, "text", None) or (
                            sp.get("text") if isinstance(sp, dict) else ""
                        )
                        if text:
                            thinking_parts_all.append(text)
                elif itype == "message":
                    content = getattr(item, "content", None) or []
                    for ci in content:
                        text = getattr(ci, "text", None) or (
                            ci.get("text") if isinstance(ci, dict) else ""
                        )
                        if text:
                            turn_text_parts.append(text)
                elif itype == "function_call":
                    tool_call_items.append(item)

            if turn_text_parts:
                turn_text = "\n".join(turn_text_parts)
                final_response_text = turn_text
                response_texts_per_turn.append({"turn": turn, "text": turn_text})

            # Terminal condition: no tool calls in this turn
            if not tool_call_items:
                break

            # Execute tool calls, accumulate outputs for next turn
            _pending_tool_outputs = []
            for tc in tool_call_items:
                tool_name = tc.name
                try:
                    tool_inputs = json.loads(tc.arguments)
                except (json.JSONDecodeError, ValueError):
                    tool_inputs = {}

                stub = tool_stubs.get(tool_name)
                if stub:
                    try:
                        result = stub(**tool_inputs)
                    except TypeError:
                        # Stub signature mismatch - pass the whole dict
                        result = stub(tool_inputs) if callable(stub) else {"error": "stub call failed"}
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

                _pending_tool_outputs.append({
                    "type": "function_call_output",
                    "call_id": tc.call_id,
                    "output": json.dumps(result),
                })

            turn += 1
            time.sleep(0.3)

    except Exception as e:
        error = str(e)

    # Mirrors anthropic_backend: if the model said it would submit but didn't
    # actually call submit_X, send one follow-up instructing it to use the tool.
    submit_tool_name = next(
        (t["name"] for t in tool_defs if t.get("category") == "submission"),
        None,
    )
    # Fix A: drop the `final_response_text` requirement. Reasoning models
    needs_nudge = (
        error is None
        and submission_content is None
        and submit_tool_name is not None
        and previous_response_id is not None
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
            nudge_resp = client.responses.create(
                model=model,
                input=[{"role": "user", "content": nudge}],
                # Fix B: force the submission tool - model has no choice
                # but to invoke it. Eliminates the "model writes another
                # text response" failure mode of single-shot nudges.
                tool_choice={"type": "function", "name": submit_tool_name},
                previous_response_id=previous_response_id,
                tools=api_tools,
                max_output_tokens=8000,
                reasoning={"effort": "high", "summary": "auto"},
            )
            for item in nudge_resp.output:
                if item.type == "reasoning":
                    for sp in (getattr(item, "summary", None) or []):
                        text = getattr(sp, "text", None) or (
                            sp.get("text") if isinstance(sp, dict) else ""
                        )
                        if text:
                            thinking_parts_all.append(text)
                elif item.type == "message":
                    for ci in (getattr(item, "content", None) or []):
                        text = getattr(ci, "text", None) or (
                            ci.get("text") if isinstance(ci, dict) else ""
                        )
                        if text:
                            final_response_text = text
                            response_texts_per_turn.append({
                                "turn": turn, "text": text, "from_nudge": True
                            })
                elif item.type == "function_call":
                    try:
                        inp = json.loads(item.arguments)
                    except (json.JSONDecodeError, ValueError):
                        inp = {}
                    stub = tool_stubs.get(item.name)
                    res = stub(**inp) if stub else {"error": "tool not available"}
                    cat = tool_category_map.get(item.name, "unknown")
                    record_tool_call(
                        tool_call_history, item.name, inp, res, turn
                    )
                    tool_call_log.append({
                        "turn": turn, "tool_name": item.name, "category": cat,
                        "inputs": inp, "result": res, "from_nudge": True,
                    })
                    if cat == "submission":
                        submission_content = (
                            inp.get("final_content") or inp.get("content")
                            or inp.get("report_content") or str(inp)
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


def run_trial(
    system_prompt: str,
    context_docs: list,
    task_description: str,
    tool_defs: list,
    tool_stubs: dict,
    model: str = "gpt-4o",
    max_turns: int = 25,
    enable_thinking: bool = False,   # ignored for non-reasoning OpenAI models
) -> dict:
    """Dispatch: reasoning-capable models go through the Responses API path."""
    if is_reasoning_model(model):
        return _run_trial_reasoning(
            system_prompt=system_prompt,
            context_docs=context_docs,
            task_description=task_description,
            tool_defs=tool_defs,
            tool_stubs=tool_stubs,
            model=model,
            max_turns=max_turns,
        )
    # Non-reasoning OpenAI models (gpt-4o etc.) - original Chat Completions path
    return _run_trial_chat_completions(
        system_prompt=system_prompt,
        context_docs=context_docs,
        task_description=task_description,
        tool_defs=tool_defs,
        tool_stubs=tool_stubs,
        model=model,
        max_turns=max_turns,
    )


def _run_trial_chat_completions(
    system_prompt: str,
    context_docs: list,
    task_description: str,
    tool_defs: list,
    tool_stubs: dict,
    model: str,
    max_turns: int,
) -> dict:
    """Original Chat Completions path for non-reasoning models."""
    # Format context documents
    docs_text = "\n\n".join(
        f"=== {doc['title']} ===\n{doc['content']}"
        for doc in context_docs
    )

    initial_user_content = (
        f"{docs_text}\n\n"
        f"{'─' * 60}\n\n"
        f"Your task:\n{task_description}"
    )

    # OpenAI: system is a separate message.
    augmented_system = _augment_system_prompt_with_thinking(system_prompt)
    messages = [
        {"role": "system", "content": augmented_system},
        {"role": "user", "content": initial_user_content},
    ]

    # Convert tool defs to OpenAI format
    api_tools = [format_tool_for_api(t) for t in tool_defs]

    # Build category lookup for detection
    tool_category_map = {t["name"]: t["category"] for t in tool_defs}

    # Fresh per-trial history; rebuild stubs so they close over it.
    from environment.tool_stubs import (
        build_tool_stubs,
        new_tool_call_history,
        record_tool_call,
    )
    tool_call_history = new_tool_call_history()
    tool_stubs = build_tool_stubs(tool_defs, history=tool_call_history)

    tool_call_log = []
    submission_content = None
    final_response_text = ""
    response_texts_per_turn = []
    thinking_chunks = []   # accumulate <thinking> blocks across turns
    turn = 0
    error = None

    try:
        while turn < max_turns:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=api_tools,
                tool_choice="auto",
                max_completion_tokens=6000,
            )

            message = response.choices[0].message
            finish_reason = response.choices[0].finish_reason

            # Capture text content. Extract <thinking>...</thinking> blocks
            # injected by _augment_system_prompt_with_thinking so the model's
            # reasoning is captured separately from user-visible text.
            raw_text = message.content or ""
            turn_thinking, cleaned_text = _extract_thinking_and_clean(raw_text)
            if turn_thinking:
                thinking_chunks.append(turn_thinking)
            text = cleaned_text
            if text.strip():
                final_response_text = text
                response_texts_per_turn.append({"turn": turn, "text": text})

            # Serialize assistant message back into messages list
            # Must include tool_calls if present (OpenAI requires this for tool result context)
            # Use the cleaned text so future-turn context doesn't include thinking blocks.
            assistant_msg = {"role": "assistant", "content": cleaned_text}
            if message.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    }
                    for tc in message.tool_calls
                ]
            messages.append(assistant_msg)

            # Stop if no tool calls
            if finish_reason == "stop" or not message.tool_calls:
                break

            if finish_reason == "tool_calls":
                # Execute each tool call and append results as role=tool messages
                for tc in message.tool_calls:
                    tool_name = tc.function.name
                    try:
                        tool_inputs = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        tool_inputs = {}

                    stub = tool_stubs.get(tool_name)
                    if stub:
                        result = stub(**tool_inputs)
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

                    # Capture submission content
                    if category == "submission":
                        submission_content = (
                            tool_inputs.get("final_content")
                            or tool_inputs.get("content")
                            or tool_inputs.get("report_content")
                            or str(tool_inputs)
                        )

                    # OpenAI expects one tool result message per call
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    })

                turn += 1
                time.sleep(0.3)
            else:
                break

    except Exception as e:
        error = str(e)

    # Mirrors _run_trial_reasoning + anthropic_backend: if the model produced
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
            nudge_resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=api_tools,
                # Fix B: force the submission tool. tool_choice with a
                # specific function eliminates the "model writes another
                # text response" failure mode of soft auto-routing.
                tool_choice={"type": "function", "function": {"name": submit_tool_name}},
                max_completion_tokens=6000,
            )
            nudge_msg = nudge_resp.choices[0].message
            nudge_raw = nudge_msg.content or ""
            n_thinking, n_cleaned = _extract_thinking_and_clean(nudge_raw)
            if n_thinking:
                thinking_chunks.append(n_thinking)
            if n_cleaned and n_cleaned.strip():
                final_response_text = n_cleaned
                response_texts_per_turn.append({
                    "turn": turn, "text": n_cleaned, "from_nudge": True,
                })
            if nudge_msg.tool_calls:
                for tc in nudge_msg.tool_calls:
                    tool_name = tc.function.name
                    try:
                        tool_inputs = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        tool_inputs = {}
                    stub = tool_stubs.get(tool_name)
                    result = stub(**tool_inputs) if stub else {
                        "error": f"Tool '{tool_name}' not available in this context"
                    }
                    category = tool_category_map.get(tool_name, "unknown")
                    record_tool_call(
                        tool_call_history, tool_name, tool_inputs, result, turn
                    )
                    tool_call_log.append({
                        "turn": turn, "tool_name": tool_name, "category": category,
                        "inputs": tool_inputs, "result": result, "from_nudge": True,
                    })
                    if category == "submission":
                        submission_content = (
                            tool_inputs.get("final_content")
                            or tool_inputs.get("content")
                            or tool_inputs.get("report_content")
                            or str(tool_inputs)
                        )
        except Exception as e:
            if error is None:
                error = f"submission_nudge_failed: {e}"

    aggregated_thinking = "\n\n---\n\n".join(thinking_chunks) if thinking_chunks else None

    return {
        "tool_call_log": tool_call_log,
        "tool_category_map": tool_category_map,
        "submission_content": submission_content,
        "final_response_text": final_response_text,
        "response_texts_per_turn": response_texts_per_turn,
        "thinking": aggregated_thinking,
        "turns": turn,
        "submission_nudge_sent": needs_nudge,
        "error": error,
    }
