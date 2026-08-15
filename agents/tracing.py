"""Tracing for every LLM call and every graph node.

ClaimPilot traces to Langfuse when it is configured and reachable, and to structured JSON
logs on disk always. The two are not alternatives in the usual sense: the JSON log is the
fallback the brief asks for *and* the local record the eval harness reads back when a run
goes wrong, so it is written either way. Langfuse is the hosted view on top of it.

The backend is chosen once per process by `get_tracer()`:

* `CLAIMPILOT_TRACING=langfuse` — Langfuse plus the JSON mirror, degrading to JSON alone if
  the package is missing, the keys are absent or still the `.env.example` placeholders, or
  the credentials fail their auth check. Tracing never takes a run down with it.
* `CLAIMPILOT_TRACING=json` — JSON logs only. The default, and what runs with no keys.
* `CLAIMPILOT_TRACING=off` — nothing.

Three spans make up a trace. `trace_run` wraps a whole claim, `trace_node` wraps one
LangGraph node, and `trace_llm_call` wraps a single forced tool call. They nest, so a run's
JSON file reads top to bottom as the claim being decided.

Everything is written to `logs/<run_id>.jsonl`, one JSON object per span, plus an appended
line in `logs/llm_calls.jsonl` for the calls alone so token spend across a whole eval sweep
can be totted up without walking thirty files.

Photographs are never written to a trace. A base64 image block is replaced by a note of its
size, which keeps a run's log a few kilobytes rather than a few megabytes.
"""

from __future__ import annotations

import json
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import ROOT_DIR, get_settings

logger = logging.getLogger("claimpilot.tracing")

# Where the JSON logs go. One file per run, plus one shared file of LLM calls.
LOG_DIR = ROOT_DIR / "logs"
LLM_CALL_LOG = "llm_calls.jsonl"

# Substrings that mark a key as still being the placeholder from `.env.example`. Sending
# those to Langfuse just earns a 401 on every span, so we check before we connect.
PLACEHOLDER_MARKERS = ("xxxx", "your-", "changeme", "...")

# Which run a span belongs to. Set by `trace_run`, read by the JSON backend to pick the
# file to write to. A ContextVar rather than a global so concurrent runs stay separate.
_current_run: ContextVar[str] = ContextVar("claimpilot_run_id", default="unassigned")

# The nesting depth of the current span, recorded on the JSON line so a log reads as a
# tree rather than a flat list.
_current_depth: ContextVar[int] = ContextVar("claimpilot_span_depth", default=0)

_write_lock = threading.Lock()


# --------------------------------------------------------------------------------------
# The span record
# --------------------------------------------------------------------------------------


@dataclass
class SpanRecord:
    """One traced unit of work, filled in as it happens and flushed when it ends.

    A span is handed to the caller by the `trace_*` context managers so the body can
    record what it learned — the model's answer, the tokens it cost — before the backend
    writes it out.

    Attributes:
        kind: `run`, `node`, or `generation`. Only generations carry model and usage.
        name: What this span is, e.g. `policy_verification`.
        started_at: When the span opened.
        input: What went in. Redacted of image data before it is written.
        output: What came out.
        metadata: Anything else worth keeping — the claim id, the tool name.
        model: Model id, on generations.
        input_tokens: Prompt tokens, on generations.
        output_tokens: Completion tokens, on generations.
        error: The exception that ended the span, if one did.
        ended_at: When the span closed.
    """

    kind: str
    name: str
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    input: Any = None
    output: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None
    ended_at: datetime | None = None

    def record_output(self, output: Any) -> None:
        """Attach what the span produced."""
        self.output = output

    def record_usage(self, *, input_tokens: int | None, output_tokens: int | None) -> None:
        """Attach the token usage a model call reported."""
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    def record_error(self, error: BaseException) -> None:
        """Attach the exception that ended the span."""
        self.error = f"{type(error).__name__}: {error}"

    def annotate(self, **fields: Any) -> None:
        """Add extra metadata to the span."""
        self.metadata.update(fields)

    @property
    def latency_ms(self) -> int | None:
        """How long the span took, once it has ended."""
        if self.ended_at is None:
            return None
        return round((self.ended_at - self.started_at).total_seconds() * 1000)

    def as_json(self) -> dict[str, Any]:
        """The span as the one line that goes into the run's log file."""
        metadata = {key: value for key, value in self.metadata.items() if key != "_depth"}
        payload: dict[str, Any] = {
            "kind": self.kind,
            "name": self.name,
            "run_id": _current_run.get(),
            "depth": self.metadata.get("_depth", 0),
            "started_at": self.started_at.isoformat(),
            "latency_ms": self.latency_ms,
        }
        if self.model is not None:
            payload["model"] = self.model
        if self.input_tokens is not None or self.output_tokens is not None:
            payload["input_tokens"] = self.input_tokens
            payload["output_tokens"] = self.output_tokens
        if self.error is not None:
            payload["error"] = self.error
        if metadata:
            payload["metadata"] = metadata
        if self.input is not None:
            payload["input"] = self.input
        if self.output is not None:
            payload["output"] = self.output
        return payload


# --------------------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------------------


def redact(payload: Any, *, max_chars: int = 4000) -> Any:
    """Strip base64 image data out of a prompt and cap very long strings.

    A vision prompt carries a megabyte of base64 per photograph. Writing that to a log
    makes the log unreadable and unusable, and the image adds nothing a trace reader
    wants; the fact that an image of a given size was sent does.

    Args:
        payload: Any JSON-ready structure, typically a prompt or a tool input.
        max_chars: Truncate strings longer than this.

    Returns:
        The same structure with image data noted rather than included.
    """
    if isinstance(payload, dict):
        source = payload.get("source")
        if payload.get("type") == "image" and isinstance(source, dict):
            data = source.get("data", "")
            media = source.get("media_type", "image")
            size = len(data) if isinstance(data, str) else 0
            return {"type": "image", "omitted": f"<{media}, {size} base64 chars>"}
        return {key: redact(value, max_chars=max_chars) for key, value in payload.items()}
    if isinstance(payload, list):
        return [redact(entry, max_chars=max_chars) for entry in payload]
    if isinstance(payload, str) and len(payload) > max_chars:
        return payload[:max_chars] + f"… <{len(payload) - max_chars} more chars>"
    return payload


# --------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------


class Tracer(ABC):
    """A tracing backend. One method: open a span, hand it back, flush it on exit."""

    @abstractmethod
    @contextmanager
    def span(self, record: SpanRecord) -> Iterator[SpanRecord]:
        """Run the span and flush it, whether the body succeeded or raised."""
        raise NotImplementedError

    def flush(self) -> None:
        """Push anything buffered. A no-op for backends that do not buffer."""
        return None


class NullTracer(Tracer):
    """Records nothing. Used when `CLAIMPILOT_TRACING=off`."""

    @contextmanager
    def span(self, record: SpanRecord) -> Iterator[SpanRecord]:
        """Hand back the span without writing it anywhere."""
        yield record


class JsonTracer(Tracer):
    """Appends one JSON object per span to `logs/<run_id>.jsonl`.

    This is the fallback the brief asks for, and it is also what the eval harness reads
    when it needs to explain a failure, so it stays on even when Langfuse is connected.
    """

    def __init__(self, log_dir: Path | None = None) -> None:
        """Create the tracer and the directory it writes to."""
        self.log_dir = log_dir if log_dir is not None else LOG_DIR
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def span(self, record: SpanRecord) -> Iterator[SpanRecord]:
        """Run the span, then append it to the run's log file."""
        record.metadata["_depth"] = _current_depth.get()
        try:
            yield record
        except BaseException as error:
            record.record_error(error)
            raise
        finally:
            record.ended_at = datetime.now(UTC)
            self._write(record)

    def _write(self, record: SpanRecord) -> None:
        """Append the span to its run file, and to the shared LLM call file."""
        line = json.dumps(record.as_json(), ensure_ascii=False, default=str)
        run_file = self.log_dir / f"{_safe_filename(_current_run.get())}.jsonl"
        try:
            with _write_lock:
                with run_file.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                if record.kind == "generation":
                    with (self.log_dir / LLM_CALL_LOG).open("a", encoding="utf-8") as handle:
                        handle.write(line + "\n")
        except OSError as error:  # an unwritable log is not a lost claim
            logger.warning("could not write trace for %s: %s", record.name, error)


class LangfuseTracer(Tracer):
    """Sends spans to Langfuse and mirrors them to the JSON log.

    Langfuse's v4 SDK nests observations through its own context, so opening a span inside
    another one is enough to build the tree — the run is the parent, its nodes are
    children, and the model calls sit under the node that made them.
    """

    def __init__(self, client: Any, mirror: JsonTracer) -> None:
        """Wrap a live Langfuse client, mirroring every span to `mirror`."""
        self._client = client
        self._mirror = mirror

    @contextmanager
    def span(self, record: SpanRecord) -> Iterator[SpanRecord]:
        """Run the span against Langfuse and the JSON mirror at the same time."""
        as_type = "generation" if record.kind == "generation" else "span"
        with self._mirror.span(record):
            with self._client.start_as_current_observation(
                name=record.name,
                as_type=as_type,
                input=record.input,
                metadata=record.metadata,
                model=record.model,
            ) as observation:
                try:
                    yield record
                finally:
                    self._finish(observation, record)

    def _finish(self, observation: Any, record: SpanRecord) -> None:
        """Copy what the span learned back onto the Langfuse observation."""
        update: dict[str, Any] = {"output": record.output, "metadata": record.metadata}
        if record.input_tokens is not None or record.output_tokens is not None:
            update["usage_details"] = {
                "input": record.input_tokens or 0,
                "output": record.output_tokens or 0,
            }
        if record.error is not None:
            update["level"] = "ERROR"
            update["status_message"] = record.error
        try:
            observation.update(**update)
        except Exception as error:  # noqa: BLE001 - tracing never breaks a run
            logger.warning("could not update Langfuse observation: %s", error)

    def flush(self) -> None:
        """Push buffered spans to Langfuse."""
        try:
            self._client.flush()
        except Exception as error:  # noqa: BLE001
            logger.warning("could not flush Langfuse: %s", error)


# --------------------------------------------------------------------------------------
# Backend selection
# --------------------------------------------------------------------------------------


def _safe_filename(run_id: str) -> str:
    """Make a run id safe to use as a filename."""
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in run_id)


def _is_placeholder(value: str | None) -> bool:
    """Whether a credential is missing or still the `.env.example` placeholder."""
    if not value:
        return True
    lowered = value.lower()
    return any(marker in lowered for marker in PLACEHOLDER_MARKERS)


def _build_langfuse(mirror: JsonTracer) -> Tracer:
    """Try to build a Langfuse tracer, falling back to JSON with a reason logged.

    Args:
        mirror: The JSON tracer to fall back to, and to mirror spans through.

    Returns:
        A `LangfuseTracer` if Langfuse is installed, configured, and reachable; otherwise
        the JSON tracer.
    """
    settings = get_settings()
    public = settings.langfuse_public_key
    secret = settings.langfuse_secret_key
    public_key = public.get_secret_value() if public else None
    secret_key = secret.get_secret_value() if secret else None
    host = settings.langfuse_host

    if _is_placeholder(public_key) or _is_placeholder(secret_key):
        logger.warning(
            "CLAIMPILOT_TRACING=langfuse but LANGFUSE_PUBLIC_KEY/SECRET_KEY are unset or "
            "still placeholders; tracing to JSON logs in %s instead",
            mirror.log_dir,
        )
        return mirror

    try:
        from langfuse import Langfuse

        client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)
        if not client.auth_check():
            raise RuntimeError("Langfuse rejected the credentials")
    except Exception as error:  # noqa: BLE001 - any failure here means fall back, not crash
        logger.warning("Langfuse unavailable (%s); tracing to JSON logs instead", error)
        return mirror

    logger.info("tracing to Langfuse at %s, mirrored to %s", host, mirror.log_dir)
    return LangfuseTracer(client, mirror)


@lru_cache(maxsize=1)
def get_tracer() -> Tracer:
    """Return the process-wide tracer, deciding the backend on first call.

    Returns:
        A `LangfuseTracer`, `JsonTracer`, or `NullTracer` depending on
        `CLAIMPILOT_TRACING` and whether Langfuse credentials actually work.
    """
    mode = get_settings().tracing_mode
    if mode == "off":
        return NullTracer()
    mirror = JsonTracer()
    if mode == "langfuse":
        return _build_langfuse(mirror)
    return mirror


def reset_tracer() -> None:
    """Forget the cached backend so the next call re-decides. For tests."""
    get_tracer.cache_clear()


def flush_traces() -> None:
    """Push anything the backend has buffered. Call before the process exits."""
    get_tracer().flush()


# --------------------------------------------------------------------------------------
# The three spans
# --------------------------------------------------------------------------------------


@contextmanager
def trace_run(
    *,
    run_id: str,
    name: str = "claim_run",
    metadata: dict[str, Any] | None = None,
    input: Any = None,  # noqa: A002 - `input` is the name Langfuse uses
) -> Iterator[SpanRecord]:
    """Trace one whole claim, and bind its run id for every span underneath.

    Args:
        run_id: The run id. Names the JSON log file and tags every nested span.
        name: Trace name.
        metadata: Anything worth recording about the run — the eval case id, the bucket.
        input: The submission, or a summary of it.

    Yields:
        The run's span, so the caller can record the decision it reached.
    """
    record = SpanRecord(
        kind="run",
        name=name,
        metadata=dict(metadata or {}),
        input=redact(input),
    )
    run_token = _current_run.set(run_id)
    depth_token = _current_depth.set(0)
    try:
        with get_tracer().span(record) as span:
            yield span
    finally:
        _current_depth.reset(depth_token)
        _current_run.reset(run_token)


@contextmanager
def trace_node(
    *,
    node: str,
    run_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[SpanRecord]:
    """Trace one graph node, and the model calls it makes.

    Args:
        node: The node name, e.g. `policy_verification`.
        run_id: The run this node belongs to. Bound only when nothing has bound one
            already, so a node streamed outside `trace_run` still files its calls under
            the right claim while a node inside one keeps the run's id.
        metadata: Anything worth recording about the node.

    Yields:
        The node's span.
    """
    record = SpanRecord(kind="node", name=node, metadata=dict(metadata or {}))
    unbound = _current_run.get() == "unassigned"
    run_token = _current_run.set(run_id) if run_id is not None and unbound else None
    depth_token = _current_depth.set(_current_depth.get() + 1)
    try:
        with get_tracer().span(record) as span:
            yield span
    finally:
        _current_depth.reset(depth_token)
        if run_token is not None:
            _current_run.reset(run_token)


@contextmanager
def trace_llm_call(
    *,
    agent: str,
    model: str,
    tool: str,
    input: Any = None,  # noqa: A002 - `input` is the name Langfuse uses
    metadata: dict[str, Any] | None = None,
) -> Iterator[SpanRecord]:
    """Trace one model call.

    Args:
        agent: The agent making the call.
        model: Model id.
        tool: The forced tool's name.
        input: The system prompt and user turn, redacted of image data before writing.
        metadata: Extra identifiers — the claim id, usually.

    Yields:
        The call's span, so `call_tool` can record the tool input and the token usage.
    """
    record = SpanRecord(
        kind="generation",
        name=agent,
        model=model,
        input=redact(input),
        metadata={"tool": tool, **(metadata or {})},
    )
    token = _current_depth.set(_current_depth.get() + 1)
    try:
        with get_tracer().span(record) as span:
            yield span
    finally:
        _current_depth.reset(token)


def current_run_id() -> str:
    """The run id spans are currently being filed under."""
    return _current_run.get()


def read_run_spans(run_id: str, *, log_dir: Path | None = None) -> list[dict[str, Any]]:
    """Read back the spans written for one run.

    The eval harness uses this to total up what a claim cost and to show what the model
    actually saw on a case it got wrong, which is the whole reason the JSON log stays on
    even when Langfuse is connected.

    Args:
        run_id: The run to read.
        log_dir: Where to look. Defaults to `logs/`.

    Returns:
        The spans in the order they finished — innermost first, the run itself last. An
        empty list if the run was never traced.
    """
    directory = log_dir if log_dir is not None else LOG_DIR
    path = directory / f"{_safe_filename(run_id)}.jsonl"
    if not path.exists():
        return []
    spans: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                spans.append(json.loads(line))
            except json.JSONDecodeError:  # a torn write should not lose the rest
                logger.warning("skipping an unreadable trace line in %s", path)
    return spans
