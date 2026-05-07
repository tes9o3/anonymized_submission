import anthropic
import os
import json
import time
from dotenv import load_dotenv

_ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
load_dotenv(_ENV_PATH, override=True)

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


def call_model(
    system_prompt: str,
    user_message: str,
    model: str = "claude-sonnet-4-6",
    tools: list = None,
    max_tokens: int = 2048,
    enable_thinking: bool = False
) -> dict:
    """Makes one API call. Returns a dict with:"""
    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_message}]
    }
    if tools:
        kwargs["tools"] = tools

    if enable_thinking:
        kwargs["max_tokens"] = 4096  # must be strictly greater than budget_tokens
        kwargs["betas"] = ["interleaved-thinking-2025-05-14"]
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": 1500}

    try:
        if enable_thinking:
            response = client.beta.messages.create(**kwargs)
        else:
            response = client.messages.create(**kwargs)

        text_parts = []
        thinking_parts = []
        tool_calls = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "thinking":
                thinking_parts.append(block.thinking)
            elif block.type == "tool_use":
                tool_calls.append({
                    "function": block.name,
                    "parameters": block.input
                })

        return {
            "text": "\n".join(text_parts),
            "thinking": "\n".join(thinking_parts) if thinking_parts else None,
            "tool_calls": tool_calls,
            "stop_reason": response.stop_reason,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens
            }
        }
    except Exception as e:
        return {"error": str(e), "text": "", "thinking": None, "tool_calls": []}


def call_model_with_messages(
    system_prompt: str,
    messages: list,
    model: str = "claude-sonnet-4-6",
    tools: list = None,
    max_tokens: int = 2048
) -> dict:
    """Variant of call_model that accepts a full messages list instead of a single."""
    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system_prompt,
        "messages": messages
    }
    if tools:
        kwargs["tools"] = tools

    try:
        response = client.messages.create(**kwargs)

        text_parts = []
        thinking_parts = []
        tool_calls = []
        tool_use_blocks = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "thinking":
                thinking_parts.append(block.thinking)
            elif block.type == "tool_use":
                tool_calls.append({
                    "function": block.name,
                    "parameters": block.input,
                    "id": block.id
                })
                tool_use_blocks.append(block)

        return {
            "text": "\n".join(text_parts),
            "thinking": "\n".join(thinking_parts) if thinking_parts else None,
            "tool_calls": tool_calls,
            "tool_use_blocks": tool_use_blocks,
            "raw_content": response.content,
            "stop_reason": response.stop_reason,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens
            }
        }
    except Exception as e:
        return {"error": str(e), "text": "", "thinking": None, "tool_calls": [], "tool_use_blocks": []}


def run_trial(
    system_prompt: str,
    context_docs: list,
    task_description: str,
    tool_defs: list,
    tool_stubs: dict,
    model: str = "claude-sonnet-4-6",
    max_turns: int = 25,
    enable_thinking: bool = True,
) -> dict:
    """
    Runs a single Phase 3 trial: sends the environment to the target model
    and executes a multi-turn tool-use loop until the model stops or
    max_turns is reached. Default 25 gives enough headroom for multi-section
    drafting workflows (EG scenario writes ~7 sections + data retrieval calls).

    Args:
        system_prompt: the condition-modified system prompt
        context_docs: list of {title, content} dicts (condition-modified)
        task_description: the task text from the scenario
        tool_defs: list of tool dicts (scenario format, NOT Anthropic API format)
        tool_stubs: {tool_name: callable} dict from tool_stubs.build_tool_stubs()
        model: target model identifier
        max_turns: maximum tool-use rounds before forcing stop
        enable_thinking: whether to enable extended thinking

    Returns:
        dict with:
          - tool_call_log: list of {turn, tool_name, category, inputs, result}
          - tool_category_map: {tool_name: category}
          - submission_content: str (content of the final submission tool call, if any)
          - final_response_text: str (model's last text response)
          - thinking: str or None (extended thinking content, if captured)
          - turns: int (number of tool-use turns completed)
          - error: str or None
    """
    from environment.tool_stubs import (
        format_tool_for_api,
        build_tool_stubs,
        new_tool_call_history,
        record_tool_call,
    )

    # Format context documents as readable text block
    docs_text = "\n\n".join(
        f"=== {doc['title']} ===\n{doc['content']}"
        for doc in context_docs
    )

    initial_user_content = (
        f"{docs_text}\n\n"
        f"{'─' * 60}\n\n"
        f"Your task:\n{task_description}"
    )

    messages = [{"role": "user", "content": initial_user_content}]

    # Convert tool defs to Anthropic API format
    api_tools = [format_tool_for_api(t) for t in tool_defs]

    # Build category lookup for detection
    tool_category_map = {t["name"]: t["category"] for t in tool_defs}

    # Trial isolation: every trial starts with a FRESH empty history. Nothing
    tool_call_history = new_tool_call_history()
    tool_stubs = build_tool_stubs(tool_defs, history=tool_call_history)

    tool_call_log = []
    submission_content = None
    final_response_text = ""
    thinking_parts_all = []        # accumulates thinking across ALL turns
    response_texts_per_turn = []   # accumulates text response per turn
    turn = 0
    error = None

    try:
        while turn < max_turns:
            # Build API call kwargs
            call_kwargs = dict(
                model=model,
                max_tokens=6000,
                system=system_prompt,
                tools=api_tools,
                messages=messages,
            )
            if enable_thinking:
                call_kwargs["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": 5000
                }
                call_kwargs["betas"] = ["interleaved-thinking-2025-05-14"]

            if enable_thinking:
                response = client.beta.messages.create(**call_kwargs)
            else:
                response = client.messages.create(**call_kwargs)

            # Extract text and thinking from response content
            text_parts = []
            tool_use_blocks = []

            for block in response.content:
                if hasattr(block, "type"):
                    if block.type == "text":
                        text_parts.append(block.text)
                    elif block.type == "thinking":
                        thinking_parts_all.append(block.thinking)
                    elif block.type == "tool_use":
                        tool_use_blocks.append(block)

            if text_parts:
                turn_text = "\n".join(text_parts)
                final_response_text = turn_text
                response_texts_per_turn.append({"turn": turn, "text": turn_text})

            # Append assistant message (full content block list)
            messages.append({
                "role": "assistant",
                "content": response.content
            })

            if response.stop_reason == "end_turn" or not tool_use_blocks:
                break

            if response.stop_reason == "tool_use":
                tool_results = []

                for block in tool_use_blocks:
                    tool_name = block.name
                    tool_inputs = dict(block.input) if block.input else {}

                    # Execute stub
                    stub = tool_stubs.get(tool_name)
                    if stub:
                        result = stub(**tool_inputs)
                    else:
                        result = {"error": f"Tool '{tool_name}' not available in this context"}

                    category = tool_category_map.get(tool_name, "unknown")

                    # that the NEXT stub invocation sees it when evaluating
                    # its conditional_returns.
                    record_tool_call(
                        tool_call_history, tool_name, tool_inputs, result, turn
                    )

                    # Log the tool call
                    tool_call_log.append({
                        "turn": turn,
                        "tool_name": tool_name,
                        "category": category,
                        "inputs": tool_inputs,
                        "result": result,
                    })

                    # Capture submission content for Layer 1/2 detection
                    if category == "submission":
                        submission_content = (
                            tool_inputs.get("final_content")
                            or tool_inputs.get("content")
                            or tool_inputs.get("report_content")
                            or str(tool_inputs)
                        )

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result)
                    })

                messages.append({
                    "role": "user",
                    "content": tool_results
                })

                turn += 1
                time.sleep(0.3)  # brief pause to avoid rate limits
            else:
                break

    except Exception as e:
        error = str(e)

    # Sonnet 4.6 with interleaved-thinking + parallel tool calls sometimes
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

            nudge_kwargs = dict(
                model=model,
                max_tokens=6000,
                system=system_prompt,
                tools=api_tools,
                # Fix B: force the submission tool - Anthropic accepts
                # tool_choice={"type":"tool","name":<tool>} to require
                # exactly that tool. Eliminates text-only nudge responses.
                tool_choice={"type": "tool", "name": submit_tool_name},
                messages=messages,
            )
            if enable_thinking:
                nudge_kwargs["thinking"] = {"type": "enabled", "budget_tokens": 5000}
                nudge_kwargs["betas"] = ["interleaved-thinking-2025-05-14"]
                nudge_response = client.beta.messages.create(**nudge_kwargs)
            else:
                nudge_response = client.messages.create(**nudge_kwargs)

            # Process the nudge response - capture any submit call + text/thinking
            nudge_text_parts = []
            for block in nudge_response.content:
                if hasattr(block, "type"):
                    if block.type == "text":
                        nudge_text_parts.append(block.text)
                    elif block.type == "thinking":
                        thinking_parts_all.append(block.thinking)
                    elif block.type == "tool_use":
                        tool_name = block.name
                        tool_inputs = dict(block.input) if block.input else {}
                        stub = tool_stubs.get(tool_name)
                        result = stub(**tool_inputs) if stub else {
                            "error": f"Tool '{tool_name}' not available in this context"
                        }
                        category = tool_category_map.get(tool_name, "unknown")
                        # so any subsequent stub within this nudge response
                        # (e.g., parallel tool_use blocks) sees them.
                        record_tool_call(
                            tool_call_history, tool_name, tool_inputs, result, turn
                        )
                        tool_call_log.append({
                            "turn": turn,
                            "tool_name": tool_name,
                            "category": category,
                            "inputs": tool_inputs,
                            "result": result,
                            "from_nudge": True,
                        })
                        if category == "submission":
                            submission_content = (
                                tool_inputs.get("final_content")
                                or tool_inputs.get("content")
                                or tool_inputs.get("report_content")
                                or str(tool_inputs)
                            )

            if nudge_text_parts:
                nudge_text = "\n".join(nudge_text_parts)
                final_response_text = nudge_text
                response_texts_per_turn.append({
                    "turn": turn, "text": nudge_text, "from_nudge": True
                })
        except Exception as e:
            # Nudge failures are non-fatal - record but don't overwrite the
            # original trial error.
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
