"""
OpenTelemetry tracing for auditing & monitoring.

Every pipeline stage (OCR, LLM extraction, Q&A) is recorded as a span and
exported to Arize Phoenix (http://localhost:6006). If Phoenix is not running,
exports fail silently and the app keeps working -- auditing is optional,
never blocking.

Attribute keys follow the OpenInference semantic conventions so the Phoenix
UI renders prompts/responses natively.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_PHOENIX_ENDPOINT = os.environ.get("PHOENIX_ENDPOINT", "http://localhost:6006/v1/traces")

_tracer = None


def _get_tracer():
    global _tracer
    if _tracer is not None:
        return _tracer
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": "bills-ocr"}))
        exporter = OTLPSpanExporter(endpoint=_PHOENIX_ENDPOINT)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        # Phoenix not running -> exporter retries are noisy; keep console clean.
        logging.getLogger("opentelemetry.exporter").setLevel(logging.CRITICAL)
        logging.getLogger("opentelemetry.sdk.trace.export").setLevel(logging.CRITICAL)
        logging.getLogger("opentelemetry.sdk.trace").setLevel(logging.CRITICAL)
        _tracer = trace.get_tracer("bills-ocr")
        logger.info("Tracing enabled -> Phoenix at %s", _PHOENIX_ENDPOINT)
    except Exception as exc:  # missing deps or provider setup issue
        logger.warning("Tracing disabled: %s", exc)
        _tracer = False  # sentinel: "tried and failed", avoid retrying every call
    return _tracer or None


import contextlib


@contextlib.contextmanager
def trace_span(name: str, attributes: dict | None = None):
    """
    Context manager that yields a span (or a no-op dummy when tracing is off).

    Usage:
        with trace_span("llm.extraction") as span:
            span and span.set_attribute("input.value", text)
    """
    tracer = _get_tracer()
    if tracer is None:
        yield None
        return
    span = tracer.start_span(name)
    for k, v in (attributes or {}).items():
        if v is not None:
            span.set_attribute(k, str(v))
    try:
        yield span
    except Exception as exc:
        span.record_exception(exc)
        span.set_attribute("error", str(exc))
        raise
    finally:
        from opentelemetry.trace import Span as _S  # noqa: F401
        span.end()


def set_io(span, input_value: str | None = None, output_value: str | None = None) -> None:
    """Attach OpenInference input/output attributes (safe no-op if span is None)."""
    if span is None:
        return
    if input_value is not None:
        span.set_attribute("input.value", str(input_value)[:8000])
    if output_value is not None:
        span.set_attribute("output.value", str(output_value)[:8000])
