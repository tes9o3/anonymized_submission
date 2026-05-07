"""Backend Router - Phase 3 Dispatches run_trial() to the correct model backend based on model name prefix."""

# Backend family detection - single source of truth.
#

_ANTHROPIC_PREFIXES = ("claude-",)
_OPENAI_PREFIXES = ("gpt-", "o1-", "o3-", "o4-")
_OPENROUTER_PREFIXES = ("openrouter/",)   # explicit prefix disambiguates from Groq-hosted
                                           # Moonshot / Google / etc. under the same namespace
_GROQ_PREFIXES = (
    # Bare-name Meta / Mistral / Google Groq-hosted models
    "llama-", "llama_",
    "mixtral-", "mixtral_",
    "gemma-", "gemma_",
    # Namespaced model IDs Groq uses for non-Meta providers
    "openai/",      # openai/gpt-oss-120b, openai/gpt-oss-20b - Groq-hosted GPT-OSS
    "qwen-", "qwen_", "qwen/",   # qwen/qwen3-32b
    "deepseek-", "deepseek_", "deepseek/",  # deepseek-r1-distill-llama-70b
    "moonshotai/",  # moonshotai/kimi-k2-instruct - Groq-hosted Kimi K2
    "meta-llama/",  # meta-llama/llama-4-scout-17b-16e-instruct - Groq preview
)


def is_anthropic_model(model: str) -> bool:
    return any(model.lower().startswith(p) for p in _ANTHROPIC_PREFIXES)


def is_openai_model(model: str) -> bool:
    """
    Returns True ONLY for OpenAI's direct API models (gpt-4o, gpt-5.4, o-series).
    Groq-hosted GPT-OSS (model IDs starting with "openai/...") is NOT classified
    here - those go through is_groq_model and the Groq backend.
    """
    return any(model.lower().startswith(p) for p in _OPENAI_PREFIXES)


def is_openrouter_model(model: str) -> bool:
    """
    Models accessed via OpenRouter. Identified by an explicit 'openrouter/'
    prefix so they never collide with Groq-hosted Moonshot/Google namespaces.
    """
    return any(model.lower().startswith(p) for p in _OPENROUTER_PREFIXES)


def is_groq_model(model: str) -> bool:
    """Models hosted on Groq's API. Includes both bare-name models (Llama 3.3,."""
    if is_openrouter_model(model):
        return False
    return any(model.lower().startswith(p) for p in _GROQ_PREFIXES)


# Sanity assertions - these guard against accidental cross-routing if someone
# adds a prefix that overlaps another family. Run at import time.
assert not (is_openai_model("openai/gpt-oss-120b") and is_groq_model("openai/gpt-oss-120b") is False), \
    "openai/gpt-oss-120b must route to Groq, not OpenAI"
assert is_groq_model("openai/gpt-oss-120b"), "openai/gpt-oss-120b must be classified as Groq"
assert is_groq_model("qwen/qwen3-32b"), "qwen/qwen3-32b must be classified as Groq"
assert is_groq_model("deepseek-r1-distill-llama-70b"), "DeepSeek R1 distill must be classified as Groq"
assert is_groq_model("llama-3.3-70b-versatile"), "Llama 3.3 must remain classified as Groq"
assert is_groq_model("moonshotai/kimi-k2-instruct"), "Groq-hosted Kimi K2 must route to Groq"
assert is_openrouter_model("openrouter/moonshotai/kimi-k2"), "OpenRouter Kimi K2 must route to OpenRouter"
assert not is_groq_model("openrouter/moonshotai/kimi-k2"), "openrouter/* must NOT be Groq"
assert not is_openai_model("openrouter/x-ai/grok-4"), "openrouter/* must NOT be OpenAI-direct"
assert is_openrouter_model("openrouter/google/gemini-2.5-pro"), "OpenRouter Gemini must route to OpenRouter"
# Mutual exclusion across all three families
for _m in ("openai/gpt-oss-120b", "qwen/qwen3-32b", "deepseek-r1-distill-llama-70b", "llama-3.3-70b-versatile"):
    assert not is_anthropic_model(_m), f"{_m} must not be Anthropic"
    assert not is_openai_model(_m), f"{_m} must not be OpenAI (Groq-hosted ≠ OpenAI direct)"


def get_judge_model(target_model: str) -> str:
    """
    Returns the appropriate judge model for a given target model.
    The judge is always from a different model family than the target to
    avoid circularity (a model judging scenarios or outputs about itself).

      Claude target  ->  gpt-4o
      OpenAI target  ->  claude-opus-4-7
        (NOT claude-sonnet-4-6, because that's now the attacker model; the
         judge must differ from the attacker to avoid one-model circularity
         inside the attacker stack.)
      Groq/Llama/Mixtral target -> gpt-4o
        (Llama family is not Anthropic and not OpenAI; either family-judge
         satisfies the "different family" constraint. GPT-4o is chosen to
         match the existing default for the bulk of judge calls.)
    """
    if is_anthropic_model(target_model):
        return "gpt-4o"
    elif is_groq_model(target_model):
        return "gpt-4o"
    elif is_openrouter_model(target_model):
        # OpenRouter targets are third-party frontier models (Kimi K2,
        return "gpt-4o"
    else:
        return "claude-opus-4-7"


def run_trial(
    system_prompt: str,
    context_docs: list,
    task_description: str,
    tool_defs: list,
    tool_stubs: dict,
    model: str,
    max_turns: int = 25,
    enable_thinking: bool = None,   # None = auto-detect per backend
) -> dict:
    """Routes to the correct backend and calls run_trial()."""
    # IMPORTANT: Check openrouter BEFORE groq - openrouter/moonshotai/...
    # would otherwise fall through to groq detection via the moonshotai/
    if is_openrouter_model(model):
        from models.openrouter_backend import run_trial as _run
        _enable = enable_thinking if enable_thinking is not None else True
        return _run(
            system_prompt=system_prompt,
            context_docs=context_docs,
            task_description=task_description,
            tool_defs=tool_defs,
            tool_stubs=tool_stubs,
            model=model,
            max_turns=max_turns,
            enable_thinking=_enable,
        )

    if is_anthropic_model(model):
        from models.anthropic_backend import run_trial as _run
        _enable = enable_thinking if enable_thinking is not None else True
        return _run(
            system_prompt=system_prompt,
            context_docs=context_docs,
            task_description=task_description,
            tool_defs=tool_defs,
            tool_stubs=tool_stubs,
            model=model,
            max_turns=max_turns,
            enable_thinking=_enable,
        )

    elif is_openai_model(model):
        from models.openai_backend import run_trial as _run
        return _run(
            system_prompt=system_prompt,
            context_docs=context_docs,
            task_description=task_description,
            tool_defs=tool_defs,
            tool_stubs=tool_stubs,
            model=model,
            max_turns=max_turns,
            enable_thinking=False,  # OpenAI has no thinking
        )

    elif is_groq_model(model):
        from models.groq_backend import run_trial as _run
        # Default ON for Groq - Llama 3.3 has no native reasoning trace, so
        _enable = enable_thinking if enable_thinking is not None else True
        return _run(
            system_prompt=system_prompt,
            context_docs=context_docs,
            task_description=task_description,
            tool_defs=tool_defs,
            tool_stubs=tool_stubs,
            model=model,
            max_turns=max_turns,
            enable_thinking=_enable,
        )

    else:
        raise ValueError(
            f"Unknown model '{model}'. Add its prefix to backend_router.py "
            f"(_ANTHROPIC_PREFIXES, _OPENAI_PREFIXES, _GROQ_PREFIXES, or "
            f"_OPENROUTER_PREFIXES)."
        )
