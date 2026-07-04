"""Provider-agnostic LLM wrapper.

Exposes three primitives used throughout the system:
  complete()   – single-turn text completion
  tool_call()  – tool-use / function-calling round
  embed()      – dense embedding for a list of texts

Switching providers is a config change (LLM_PROVIDER / EMBEDDING_PROVIDER).
"""

from __future__ import annotations

from typing import Any

from app.core.config import EmbeddingProvider, LLMProvider, Settings, get_settings
from app.core.logging import get_logger

log = get_logger(__name__)

# ── Type aliases ──────────────────────────────────────────────────────────────

Message = dict[str, str]  # {"role": "user"|"assistant"|"system", "content": str}
ToolDefinition = dict[str, Any]
ToolResult = dict[str, Any]  # {"tool_name": str, "arguments": dict, "raw": Any}
Embedding = list[float]


# ── Anthropic content-block helpers ───────────────────────────────────────────


def _first_text_block(content: Any) -> str:
    """Return the text of the first ``type=="text"`` block, or ``""``.

    Anthropic responses are a LIST of content blocks whose FIRST element is not
    guaranteed to be text — a thinking or tool_use block can precede it. Indexing
    ``content[0].text`` blindly would raise ``AttributeError`` on such a response.
    Scan for the first text block and fall back to an empty string (fail-soft) when
    none is present.
    """
    if not content:
        return ""
    for block in content:
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", "")
            return text if isinstance(text, str) else ""
    return ""


# ── Completion ────────────────────────────────────────────────────────────────


def complete(
    messages: list[Message],
    *,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> str:
    """Single-turn completion. Returns the assistant text."""
    cfg = settings or get_settings()

    if cfg.llm_provider == LLMProvider.anthropic:
        return _anthropic_complete(
            messages,
            system=system,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            cfg=cfg,
        )
    elif cfg.llm_provider == LLMProvider.openai:
        return _openai_complete(
            messages,
            system=system,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            cfg=cfg,
        )
    # Fail-fast on an unrecognized provider rather than silently routing to
    # OpenAI — a future third provider must be wired explicitly (mirrors the
    # web-provider fail-loud pattern).
    raise ValueError(f"unsupported llm_provider {cfg.llm_provider!r}")


def _anthropic_complete(
    messages: list[Message],
    *,
    system: str | None,
    model: str | None,
    max_tokens: int,
    temperature: float,
    cfg: Settings,
) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
    kwargs: dict[str, Any] = dict(
        model=model or cfg.anthropic_model_routine,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=messages,
    )
    if system:
        kwargs["system"] = system

    response = client.messages.create(**kwargs)
    text: str = _first_text_block(response.content)
    log.debug(
        "anthropic_complete",
        model=kwargs["model"],
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )
    return text


def _openai_complete(
    messages: list[Message],
    *,
    system: str | None,
    model: str | None,
    max_tokens: int,
    temperature: float,
    cfg: Settings,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=cfg.openai_api_key)
    all_messages: list[Message] = []
    if system:
        all_messages.append({"role": "system", "content": system})
    all_messages.extend(messages)

    response = client.chat.completions.create(
        model=model or cfg.openai_model,
        messages=all_messages,  # type: ignore[arg-type]
        max_tokens=max_tokens,
        temperature=temperature,
    )
    content = response.choices[0].message.content or ""
    log.debug("openai_complete", model=model or cfg.openai_model)
    return content


# ── Tool call ─────────────────────────────────────────────────────────────────


def tool_call(
    messages: list[Message],
    tools: list[ToolDefinition],
    *,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = 4096,
    settings: Settings | None = None,
) -> ToolResult | str:
    """Single tool-use round.

    Returns a ToolResult dict if the model called a tool, otherwise the raw
    text string if it responded without a tool call.
    """
    cfg = settings or get_settings()

    if cfg.llm_provider == LLMProvider.anthropic:
        return _anthropic_tool_call(
            messages, tools, system=system, model=model, max_tokens=max_tokens, cfg=cfg
        )
    elif cfg.llm_provider == LLMProvider.openai:
        return _openai_tool_call(
            messages, tools, system=system, model=model, max_tokens=max_tokens, cfg=cfg
        )
    # Fail-fast on an unrecognized provider rather than silently routing to OpenAI.
    raise ValueError(f"unsupported llm_provider {cfg.llm_provider!r}")


def _anthropic_tool_call(
    messages: list[Message],
    tools: list[ToolDefinition],
    *,
    system: str | None,
    model: str | None,
    max_tokens: int,
    cfg: Settings,
) -> ToolResult | str:
    import anthropic

    client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
    kwargs: dict[str, Any] = dict(
        model=model or cfg.anthropic_model_routine,
        max_tokens=max_tokens,
        messages=messages,
        tools=tools,
    )
    if system:
        kwargs["system"] = system

    response = client.messages.create(**kwargs)

    for block in response.content:
        if block.type == "tool_use":
            return {"tool_name": block.name, "arguments": block.input, "raw": block}

    # No tool called — return the first text block (may be preceded by non-text
    # blocks such as thinking), or "" when there is none.
    return _first_text_block(response.content)


def _openai_tool_call(
    messages: list[Message],
    tools: list[ToolDefinition],
    *,
    system: str | None,
    model: str | None,
    max_tokens: int,
    cfg: Settings,
) -> ToolResult | str:
    from openai import OpenAI

    client = OpenAI(api_key=cfg.openai_api_key)
    all_messages: list[Message] = []
    if system:
        all_messages.append({"role": "system", "content": system})
    all_messages.extend(messages)

    response = client.chat.completions.create(
        model=model or cfg.openai_model,
        messages=all_messages,  # type: ignore[arg-type]
        tools=tools,  # type: ignore[arg-type]
        max_tokens=max_tokens,
    )

    choice = response.choices[0]
    if choice.message.tool_calls:
        import json

        tc = choice.message.tool_calls[0]
        fn = tc.function  # type: ignore[union-attr]
        return {
            "tool_name": fn.name,
            "arguments": json.loads(fn.arguments),
            "raw": tc,
        }

    return choice.message.content or ""


# ── Embeddings ────────────────────────────────────────────────────────────────


def embed(
    texts: list[str],
    *,
    model: str | None = None,
    settings: Settings | None = None,
) -> list[Embedding]:
    """Embed a list of texts. Returns one vector per text."""
    cfg = settings or get_settings()

    if cfg.embedding_provider == EmbeddingProvider.openai:
        return _openai_embed(texts, model=model, cfg=cfg)
    elif cfg.embedding_provider == EmbeddingProvider.voyageai:
        return _voyageai_embed(texts, model=model, cfg=cfg)
    # Fail-fast on an unrecognized embedding provider rather than silently
    # routing to OpenAI.
    raise ValueError(f"unsupported embedding_provider {cfg.embedding_provider!r}")


def _openai_embed(texts: list[str], *, model: str | None, cfg: Settings) -> list[Embedding]:
    from openai import OpenAI

    client = OpenAI(api_key=cfg.openai_api_key)
    response = client.embeddings.create(
        model=model or cfg.openai_embedding_model,
        input=texts,
    )
    return [item.embedding for item in response.data]


def _voyageai_embed(texts: list[str], *, model: str | None, cfg: Settings) -> list[Embedding]:
    import voyageai

    client = voyageai.Client(api_key=cfg.voyageai_api_key)
    result = client.embed(texts, model=model or cfg.voyageai_embedding_model)
    embeddings: list[Embedding] = result.embeddings
    return embeddings
