"""Tests for the tracing layer.

Two things need proving. First, that a trace records what actually happened — the nesting,
the token usage, the exception that ended a span — because a trace nobody can trust is
worse than no trace at all. Second, that tracing never takes a run down with it: a missing
Langfuse package, a placeholder key, a read-only log directory, and a failing model call
must all leave the claim being decided.

The suite's `_traces_go_nowhere` fixture points the module at a null backend, so these
tests opt back in with an explicit `JsonTracer` writing to a tmp_path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agents import tracing
from agents.tracing import (
    JsonTracer,
    NullTracer,
    SpanRecord,
    _is_placeholder,
    read_run_spans,
    redact,
    trace_llm_call,
    trace_node,
    trace_run,
)


@pytest.fixture
def json_tracer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JsonTracer:
    """A JSON tracer writing to a throwaway directory, installed as the backend."""
    tracer = JsonTracer(tmp_path / "logs")
    monkeypatch.setattr(tracing, "get_tracer", lambda: tracer)
    return tracer


def spans_for(tracer: JsonTracer, run_id: str) -> list[dict[str, Any]]:
    """Read back the spans a run wrote to the throwaway log directory."""
    return read_run_spans(run_id, log_dir=tracer.log_dir)


# --------------------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------------------


def test_redact_replaces_base64_image_data_with_a_note_of_its_size() -> None:
    """A photograph is recorded as having been sent, not written into the log."""
    prompt = [
        {"type": "text", "text": "What is damaged?"},
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": "A" * 50_000},
        },
    ]

    redacted = redact(prompt)

    assert redacted[0] == {"type": "text", "text": "What is damaged?"}
    assert redacted[1] == {"type": "image", "omitted": "<image/jpeg, 50000 base64 chars>"}
    assert "AAAA" not in json.dumps(redacted)


def test_redact_truncates_a_very_long_string() -> None:
    """A thousand-character clause quote does not become the whole log line."""
    redacted = redact({"quote": "x" * 5000}, max_chars=100)

    assert redacted["quote"].startswith("x" * 100)
    assert "4900 more chars" in redacted["quote"]


def test_redact_leaves_ordinary_payloads_alone() -> None:
    """Anything that is not an image or an overlong string passes through untouched."""
    payload = {"peril": "collision", "confidence": 0.9, "clauses": ["§5.2.1"], "waived": False}

    assert redact(payload) == payload


# --------------------------------------------------------------------------------------
# The JSON backend
# --------------------------------------------------------------------------------------


def test_a_run_writes_one_file_named_for_the_run(json_tracer: JsonTracer) -> None:
    """Each claim gets its own log, which is what makes a run readable after the fact."""
    with trace_run(run_id="eval-CP-1", metadata={"bucket": "clean_approval"}):
        pass

    assert (json_tracer.log_dir / "eval-CP-1.jsonl").exists()
    (span,) = spans_for(json_tracer, "eval-CP-1")
    assert span["kind"] == "run"
    assert span["metadata"]["bucket"] == "clean_approval"
    assert span["latency_ms"] >= 0


def test_nested_spans_record_their_depth_and_run(json_tracer: JsonTracer) -> None:
    """A node's model call is filed under the node, and the node under the run."""
    with trace_run(run_id="run-1"):
        with trace_node(node="policy_verification"):
            with trace_llm_call(agent="policy_verification", model="claude-sonnet-5", tool="t"):
                pass

    spans = spans_for(json_tracer, "run-1")
    # Spans are written as they close, so the innermost lands first.
    assert [(span["kind"], span["depth"]) for span in spans] == [
        ("generation", 2),
        ("node", 1),
        ("run", 0),
    ]
    assert {span["run_id"] for span in spans} == {"run-1"}


def test_a_generation_records_model_and_token_usage(json_tracer: JsonTracer) -> None:
    """Token spend is on the span, because nothing else in the system knows it."""
    with trace_run(run_id="run-2"):
        with trace_llm_call(agent="intake", model="claude-sonnet-5", tool="record_claim") as span:
            span.record_usage(input_tokens=1905, output_tokens=405)
            span.record_output({"peril_claimed": "collision"})

    (generation, _run) = spans_for(json_tracer, "run-2")
    assert generation["model"] == "claude-sonnet-5"
    assert generation["input_tokens"] == 1905
    assert generation["output_tokens"] == 405
    assert generation["output"] == {"peril_claimed": "collision"}
    assert generation["metadata"]["tool"] == "record_claim"


def test_a_failing_span_is_written_with_its_error_and_the_error_still_raises(
    json_tracer: JsonTracer,
) -> None:
    """Tracing records the failure without swallowing it."""
    with pytest.raises(RuntimeError, match="the API is down"):
        with trace_run(run_id="run-3"):
            with trace_llm_call(agent="intake", model="m", tool="t"):
                raise RuntimeError("the API is down")

    generation, run = spans_for(json_tracer, "run-3")
    assert generation["error"] == "RuntimeError: the API is down"
    assert run["error"] == "RuntimeError: the API is down"


def test_a_vision_prompt_is_traced_without_its_photographs(json_tracer: JsonTracer) -> None:
    """The log stays kilobytes even when the prompt was megabytes."""
    source = {"type": "base64", "media_type": "image/png", "data": "Z" * 80_000}
    prompt = [{"type": "image", "source": source}]

    with trace_run(run_id="run-4"):
        with trace_llm_call(agent="damage_assessment", model="m", tool="t", input=prompt):
            pass

    written = (json_tracer.log_dir / "run-4.jsonl").read_text(encoding="utf-8")
    assert "ZZZZ" not in written
    assert "80000 base64 chars" in written


def test_generations_are_also_appended_to_the_shared_call_log(json_tracer: JsonTracer) -> None:
    """Token spend across a whole sweep can be totted up without walking every run file."""
    for index in (1, 2):
        with trace_run(run_id=f"run-{index}"):
            with trace_llm_call(agent="intake", model="m", tool="t"):
                pass
            with trace_node(node="policy_verification"):
                pass

    lines = (json_tracer.log_dir / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2, "only generations belong in the call log"
    assert {json.loads(line)["run_id"] for line in lines} == {"run-1", "run-2"}


def test_a_node_binds_the_run_id_when_nothing_else_has(json_tracer: JsonTracer) -> None:
    """A streamed graph traces to the right claim without a surrounding run span."""
    with trace_node(node="intake", run_id="streamed-9"):
        with trace_llm_call(agent="intake", model="m", tool="t"):
            pass

    spans = spans_for(json_tracer, "streamed-9")
    assert {span["run_id"] for span in spans} == {"streamed-9"}


def test_a_node_inside_a_run_keeps_the_runs_id(json_tracer: JsonTracer) -> None:
    """The run wins, so one claim's spans never split across two files."""
    with trace_run(run_id="the-run"):
        with trace_node(node="intake", run_id="ignored"):
            pass

    assert spans_for(json_tracer, "ignored") == []
    assert len(spans_for(json_tracer, "the-run")) == 2


def test_an_unwritable_log_directory_does_not_break_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A claim is worth more than its trace."""
    tracer = JsonTracer(tmp_path / "logs")
    monkeypatch.setattr(tracing, "get_tracer", lambda: tracer)
    tracer.log_dir.chmod(0o500)  # readable, not writable

    try:
        with trace_run(run_id="run-5") as span:
            span.record_output({"decision": "APPROVE"})
    finally:
        tracer.log_dir.chmod(0o700)


def test_read_run_spans_returns_nothing_for_a_run_that_was_never_traced(
    json_tracer: JsonTracer,
) -> None:
    """The eval harness asks for traces it may not have; that is not an error."""
    assert read_run_spans("never-happened", log_dir=json_tracer.log_dir) == []


# --------------------------------------------------------------------------------------
# Backend selection
# --------------------------------------------------------------------------------------


def test_the_null_tracer_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`CLAIMPILOT_TRACING=off` means off."""
    monkeypatch.setattr(tracing, "get_tracer", NullTracer)
    monkeypatch.setattr(tracing, "LOG_DIR", tmp_path / "logs")

    with trace_run(run_id="run-6"):
        with trace_llm_call(agent="intake", model="m", tool="t"):
            pass

    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize(
    "value",
    [None, "", "pk-lf-xxxxxxxxxxxxxxxx", "sk-lf-xxxx", "your-key-here", "changeme"],
)
def test_placeholder_credentials_are_recognised(value: str | None) -> None:
    """The `.env.example` values must not be sent to Langfuse to earn a 401 per span."""
    assert _is_placeholder(value)


def test_a_real_looking_credential_is_not_a_placeholder() -> None:
    """A key that looks issued is treated as issued."""
    assert not _is_placeholder("pk-lf-8c4e1a02-77bd-4f31-9d55-0e2a6b3c9f14")


def test_langfuse_falls_back_to_json_when_the_keys_are_placeholders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asking for Langfuse without keys gets the JSON logs, not a crash."""
    from config import Settings

    mirror = JsonTracer(tmp_path / "logs")
    monkeypatch.setattr(
        tracing,
        "get_settings",
        lambda: Settings(
            LANGFUSE_PUBLIC_KEY="pk-lf-xxxxxxxxxxxxxxxx",
            LANGFUSE_SECRET_KEY="sk-lf-xxxxxxxxxxxxxxxx",
        ),
    )

    assert tracing._build_langfuse(mirror) is mirror


def test_langfuse_falls_back_to_json_when_the_credentials_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live but unauthorised Langfuse is a degradation, not an outage."""
    from config import Settings

    mirror = JsonTracer(tmp_path / "logs")
    monkeypatch.setattr(
        tracing,
        "get_settings",
        lambda: Settings(
            LANGFUSE_PUBLIC_KEY="pk-lf-8c4e1a02-77bd-4f31-9d55-0e2a6b3c9f14",
            LANGFUSE_SECRET_KEY="sk-lf-8c4e1a02-77bd-4f31-9d55-0e2a6b3c9f14",
        ),
    )

    class RejectingLangfuse:
        def __init__(self, **_: Any) -> None: ...

        def auth_check(self) -> bool:
            return False

    monkeypatch.setitem(
        __import__("sys").modules, "langfuse", type("m", (), {"Langfuse": RejectingLangfuse})
    )

    assert tracing._build_langfuse(mirror) is mirror


# --------------------------------------------------------------------------------------
# The span record itself
# --------------------------------------------------------------------------------------


def test_a_span_with_no_usage_omits_the_token_fields() -> None:
    """A node span is not a generation and should not pretend to have cost tokens."""
    record = SpanRecord(kind="node", name="intake")
    payload = record.as_json()

    assert "input_tokens" not in payload
    assert "model" not in payload


def test_as_json_does_not_consume_the_records_metadata() -> None:
    """Reading a span twice gives the same answer both times."""
    record = SpanRecord(kind="node", name="intake", metadata={"_depth": 2, "claim_id": "CP-1"})

    first, second = record.as_json(), record.as_json()

    assert first == second
    assert first["depth"] == 2
    assert first["metadata"] == {"claim_id": "CP-1"}
