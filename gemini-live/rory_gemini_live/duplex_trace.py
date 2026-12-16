"""OpenInference events for Live Interactions, which has no turn boundaries.

Record the session's cumulative usage once. Its individual messages are
history, including the two halves of a transcript split by a tool call.
"""

import json
from time import time_ns

from opentelemetry import trace


class DuplexTrace:
    def __init__(self, setup, on_speech):
        self.tracer = trace.get_tracer(__name__)
        self.model = setup["model"]
        self.on_speech = on_speech
        self.sources = {}
        self.parts = {}
        self.started = {}
        self.usage = {}
        self.session = self.tracer.start_span("gemini_duplex.session")
        self.session.set_attribute("openinference.span.kind", "LLM")
        self.session.set_attribute("llm.model_name", self.model)
        self.session.set_attribute("llm.input_messages.0.message.role", "system")
        self.session.set_attribute(
            "llm.input_messages.0.message.content", setup["system_instruction"]
        )
        for i, tool in enumerate(setup["tools"]):
            self.session.set_attribute(
                f"llm.tools.{i}.tool.json_schema", json.dumps(tool)
            )

    def message(self, role, content=None, *, at=None, call=None, result_id=None):
        output = role == "assistant"
        key = (
            "llm.output_messages.0.message"
            if output
            else "llm.input_messages.0.message"
        )
        with self.tracer.start_as_current_span("gemini_duplex.message") as span:
            span.set_attribute("openinference.span.kind", "LLM")
            span.set_attribute("llm.model_name", self.model)
            span.set_attribute("veris.trace.history_only", True)
            span.set_attribute(key + ".role", role)
            if content:
                span.set_attribute(key + ".content", content)
            if output and at:
                span.set_attribute("veris.trace.speech_at_ns", at)
            if call:
                tool = key + ".tool_calls.0.tool_call"
                span.set_attribute(tool + ".id", call["call_id"])
                span.set_attribute(tool + ".function.name", call["name"])
                span.set_attribute(
                    tool + ".function.arguments", json.dumps(call.get("arguments", {}))
                )
            if result_id:
                span.set_attribute(key + ".tool_call_id", result_id)

    def transcript(self, event):
        tid = event["transcript_id"]
        match event["event_type"]:
            case "output.transcript.start":
                self.sources[tid] = {"model": "assistant", "user": "user"}[
                    event["source"]
                ]
            case "output.transcript.delta":
                if event["transcription_type"] == "final":
                    self.started.setdefault(tid, time_ns())
                    self.parts.setdefault(tid, []).append(event["text"])
            case "output.transcript.stop":
                self.flush(tid)
                del self.sources[tid]

    def flush(self, tid=None):
        for key in list(self.parts):
            if tid is not None and key != tid:
                continue
            text = "".join(self.parts.pop(key)).strip()
            at = self.started.pop(key)
            if text:
                role = self.sources[key]
                self.on_speech(role, text)
                self.message(role, text, at=at)

    def close(self):
        self.flush()
        thoughts = self.usage.get("total_thought_tokens", 0)
        counts = {
            "prompt": self.usage.get("total_input_tokens", 0),
            "prompt_details.cache_read": self.usage.get("total_cached_tokens", 0),
            "completion": self.usage.get("total_output_tokens", 0) + thoughts,
            "completion_details.reasoning": thoughts,
        }
        for kind, count in counts.items():
            self.session.set_attribute("llm.token_count." + kind, count)
        self.session.end()
