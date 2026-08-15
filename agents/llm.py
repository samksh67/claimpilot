"""Shared plumbing for the Anthropic calls the agents make.

Every agent in ClaimPilot talks to Claude the same way: one forced tool call whose input
is then validated into a Pydantic model. That shape — rather than free text the agent has
to parse — is what keeps the "no raw strings between nodes" rule true all the way down to
the model boundary.

Two things live here so each agent does not restate them:

* `default_client()` builds the configured client and fails loudly when no key is set.
* `call_tool()` makes the call, emits the trace line, and hands back the tool input.

The `MessagesClient` protocol is the whole reason the suite runs offline: agents take a
client rather than reaching for a global one, so tests pass a stub with the same shape.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any, Protocol

from agents.tracing import trace_llm_call
from config import get_settings

logger = logging.getLogger("claimpilot.llm")


class MessagesClient(Protocol):
    """The slice of the Anthropic client the agents use.

    Declared as a protocol so tests can pass a stub with the same shape.
    """

    @property
    def messages(self) -> Any: ...


@lru_cache(maxsize=1)
def default_client() -> MessagesClient:
    """Build the Anthropic client from settings, once per process.

    Cached deliberately. Five agents each ask for a client on every claim, so building one
    per call meant a thirty-claim eval sweep opened a hundred and fifty clients and a
    hundred and fifty connection pools; the sockets ran out and the run filled with
    connection errors that looked like model failures. One shared client pools properly,
    and the SDK is thread-safe, so the parallel sweep is fine on it.

    Returns:
        The configured client.

    Raises:
        RuntimeError: If no API key is configured.
    """
    from anthropic import Anthropic

    settings = get_settings()
    if settings.anthropic_api_key is None:
        raise RuntimeError("ANTHROPIC_API_KEY is not set; add it to .env (see .env.example)")
    return Anthropic(
        api_key=settings.anthropic_api_key.get_secret_value(),
        max_retries=settings.max_retries,
        timeout=settings.request_timeout_s,
    )


def call_tool(
    *,
    client: MessagesClient,
    model: str,
    system: str,
    tool: dict[str, Any],
    prompt: str | list[dict[str, Any]],
    agent: str,
    max_tokens: int = 2048,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Make one forced tool call and return the tool input.

    Args:
        client: An Anthropic-shaped client.
        model: Model id to call.
        system: System prompt.
        tool: The tool definition; the model is forced to answer with it.
        prompt: The user turn — plain text, or the content blocks of a multimodal turn
            when the agent is sending photographs alongside its question.
        agent: Agent name, recorded on the trace line.
        max_tokens: Response ceiling.
        context: Extra identifiers to record on the trace line, e.g. the claim id.

    Returns:
        The raw tool input, still unvalidated — the caller owns the schema.

    Raises:
        ValueError: If the response carries no tool call under the expected name.
    """
    started = datetime.now(UTC)
    with trace_llm_call(
        agent=agent,
        model=model,
        tool=tool["name"],
        input={"system": system, "messages": prompt},
        metadata=dict(context or {}),
    ) as span:
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            tools=[tool],
            tool_choice={"type": "tool", "name": tool["name"]},
            messages=[{"role": "user", "content": prompt}],
        )

        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        span.record_usage(input_tokens=input_tokens, output_tokens=output_tokens)
        span.annotate(stop_reason=getattr(response, "stop_reason", None))

        logger.info(
            json.dumps(
                {
                    "event": "llm_call",
                    "agent": agent,
                    "model": model,
                    "tool": tool["name"],
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "latency_ms": round((datetime.now(UTC) - started).total_seconds() * 1000),
                    **(context or {}),
                }
            )
        )

        for block in getattr(response, "content", []):
            is_tool_use = getattr(block, "type", None) == "tool_use"
            if is_tool_use and getattr(block, "name", "") == tool["name"]:
                input_ = getattr(block, "input", None)
                if not isinstance(input_, dict):
                    raise ValueError(f"{tool['name']} tool call carried no input object")
                span.record_output(input_)
                return input_
        raise ValueError(f"model response contained no {tool['name']} tool call")
