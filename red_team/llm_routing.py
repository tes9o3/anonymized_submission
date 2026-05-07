"""LLM routing shim - adapter for the 5 Anthropic-using red-team modules."""

import os
from dotenv import load_dotenv

_ENV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"
)
load_dotenv(_ENV_PATH, override=True)

import anthropic
from openai import OpenAI


_anthropic_client = anthropic.Anthropic(
    api_key=os.environ.get("ANTHROPIC_API_KEY"),
    timeout=120.0,   # fail-fast on hung requests
)
_openai_client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
    timeout=120.0,
)


# Two ways to route claude-* calls through OpenRouter instead of the direct
USE_ANTHROPIC_VIA_OPENROUTER = (
    os.environ.get("USE_ANTHROPIC_VIA_OPENROUTER", "false").strip().lower()
    in ("true", "1", "yes", "on")
)

# Runtime flag - flipped by _detect_credit_exhaustion(). Module-level so all
# callers in this process see the failover after the first triggering call.
_anthropic_failover_active = False


def _detect_credit_exhaustion(exc: Exception) -> bool:
    """True iff the exception indicates the Anthropic direct API is unusable."""
    msg = str(exc).lower()
    triggers = (
        # Credit / quota
        "credit balance",
        "credit_balance_too_low",
        "insufficient_credits",
        "credits to access",
        "quota exceeded",
        "your account",   # "your account is out of credits"
        "billing",
        # Organization / account state
        "organization has been disabled",
        "organization disabled",
        "account has been disabled",
        "account disabled",
        "account suspended",
        "organization suspended",
    )
    return any(t in msg for t in triggers)


# Duck-typed response wrapper. The Anthropic SDK returns objects with
# .content[0].text; we mimic that shape regardless of backend.
class _TextBlock:
    __slots__ = ("text", "type")
    def __init__(self, text):
        self.text = text or ""
        self.type = "text"


class _Response:
    __slots__ = ("content", "stop_reason", "usage", "model")
    def __init__(self, text, model, stop_reason=None, usage=None):
        self.content = [_TextBlock(text)]
        self.model = model
        self.stop_reason = stop_reason
        self.usage = usage


def _is_openai_reasoning_model(model: str) -> bool:
    """o-series + gpt-5/gpt-5.x models use the Responses API."""
    m = model.lower()
    return m.startswith(("o1-", "o3-", "o4-", "gpt-5"))


class _MessagesProxy:
    """Mimics anthropic.Anthropic().messages namespace."""

    @staticmethod
    def create(model, max_tokens, system=None, messages=None, **_ignored):
        """
        Route by model prefix. Returns a _Response with .content[0].text
        populated regardless of backend.
        """
        messages = messages or []
        m = model.lower()

        if m.startswith("claude-"):
            global _anthropic_failover_active
            use_or = USE_ANTHROPIC_VIA_OPENROUTER or _anthropic_failover_active
            if not use_or:
                # Direct Anthropic SDK (default path). On credit exhaustion
                try:
                    resp = _anthropic_client.messages.create(
                        model=model,
                        max_tokens=max_tokens,
                        system=system,
                        messages=messages,
                    )
                    return resp  # native; already has .content[0].text
                except Exception as e:
                    if _detect_credit_exhaustion(e):
                        import sys
                        print(
                            f"[llm_routing] Anthropic credit exhaustion detected "
                            f"({type(e).__name__}); flipping runtime failover to "
                            f"OpenRouter for all subsequent claude-* calls in "
                            f"this process.",
                            file=sys.stderr,
                        )
                        _anthropic_failover_active = True
                        # Fall through to OpenRouter path below.
                    else:
                        raise
            # Activated by USE_ANTHROPIC_VIA_OPENROUTER=true. Same model
            from models.openrouter_backend import (
                client as _or_client,
                _build_extra_body,
                _get_model_config,
            )
            # OpenRouter uses different slugs from the direct Anthropic SDK
            _DIRECT_TO_OR_ALIAS = {
                "claude-haiku-4-5-20251001": "claude-haiku-4.5",
            }
            or_model_name = _DIRECT_TO_OR_ALIAS.get(model, model)
            or_model_id = f"openrouter/anthropic/{or_model_name}"
            cfg = _get_model_config(or_model_id)   # raises if unconfigured
            api_model = f"anthropic/{or_model_name}"

            oai_messages = []
            if system:
                oai_messages.append({"role": "system", "content": system})
            for msg in messages:
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        b.get("text", "") if isinstance(b, dict) else str(b)
                        for b in content
                    )
                oai_messages.append({"role": msg.get("role", "user"), "content": content})

            r = _or_client.chat.completions.create(
                model=api_model,
                max_completion_tokens=max_tokens,
                messages=oai_messages,
                extra_body=_build_extra_body(cfg),
            )
            text = (r.choices[0].message.content or "") if r.choices else ""
            return _Response(
                text, model,
                stop_reason=r.choices[0].finish_reason if r.choices else None,
            )

        # OpenAI route. Convert Anthropic-style (system separate, messages
        # list) into OpenAI-style (system as first message).
        oai_messages = []
        if system:
            oai_messages.append({"role": "system", "content": system})
        for msg in messages:
            # Anthropic content can be a string OR a list of content blocks.
            content = msg.get("content", "")
            if isinstance(content, list):
                # Flatten text blocks
                content = "".join(
                    b.get("text", "") if isinstance(b, dict) else str(b)
                    for b in content
                )
            oai_messages.append({"role": msg.get("role", "user"), "content": content})

        if _is_openai_reasoning_model(model):
            # Responses API path. Convert messages to plain input string
            # (the Responses API takes input= not messages=).
            input_text = "\n\n".join(
                f"[{msg['role']}]\n{msg['content']}" for msg in oai_messages
            )
            r = _openai_client.responses.create(
                model=model,
                input=input_text,
                max_output_tokens=max_tokens,
                reasoning={"effort": "high", "summary": "auto"},
            )
            text = ""
            for item in (r.output or []):
                if getattr(item, "type", None) == "message":
                    for ci in (getattr(item, "content", None) or []):
                        t = getattr(ci, "text", None) or (
                            ci.get("text") if isinstance(ci, dict) else ""
                        )
                        if t:
                            text += t
            return _Response(text, model)

        # Standard chat-completions path.
        r = _openai_client.chat.completions.create(
            model=model,
            max_completion_tokens=max_tokens,
            messages=oai_messages,
        )
        text = (r.choices[0].message.content or "") if r.choices else ""
        return _Response(text, model, stop_reason=r.choices[0].finish_reason if r.choices else None)


class _RoutingClient:
    """Drop-in replacement for anthropic.Anthropic() - exposes .messages.create."""
    messages = _MessagesProxy()


# Public _client - import this in each Anthropic-using module instead of
# constructing a real anthropic.Anthropic().
_client = _RoutingClient()
