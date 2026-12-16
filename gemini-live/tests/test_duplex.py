"""Offline Live Interactions protocol and parity checks."""

import asyncio
import base64
import json
from unittest.mock import Mock

import pytest
from rory_gemini_live import duplex
from starlette.websockets import WebSocketDisconnect

from rory_tools import SCHEMAS
from rory_tools.parity import (
    assert_shares_prompt_and_greeting,
    assert_uses_shared_dispatcher,
)


def test_credentials_required_at_startup(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("STRIPE_API_KEY", "fake")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"), TestClient(duplex.app):
        pass
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    with TestClient(duplex.app) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_setup():
    assert_shares_prompt_and_greeting(duplex)
    assert_uses_shared_dispatcher(duplex)
    setup = duplex.setup()
    assert setup["store"] is False
    assert setup["model"] == "gemini-live-duplex-1"
    assert setup["system_instruction"].startswith(
        duplex.AGENT_PROMPT + "\n\n" + duplex.today_context()
    )
    assert setup["system_instruction"].endswith(duplex.GREETING)
    assert setup["tools"] == [
        {
            "type": "function",
            "name": s.name,
            "description": s.description,
            "parameters": s.parameters(),
        }
        for s in SCHEMAS
    ]


def test_overlapping_captions_and_usage(monkeypatch):
    tracer = Mock()
    monkeypatch.setattr("opentelemetry.trace.get_tracer", lambda _: tracer)
    said = []
    trace = duplex.DuplexTrace(duplex.setup(), lambda *args: said.append(args))
    trace.message = Mock()
    for tid, source in [("u", "user"), ("a", "model")]:
        trace.transcript(
            {
                "event_type": "output.transcript.start",
                "transcript_id": tid,
                "source": source,
            }
        )
    for tid, kind, text in [
        ("u", "interim", "no"),
        ("u", "final", "one"),
        ("a", "final", "aha"),
        ("u", "final", " two"),
    ]:
        trace.transcript(
            {
                "event_type": "output.transcript.delta",
                "transcript_id": tid,
                "transcription_type": kind,
                "text": text,
            }
        )
    trace.transcript({"event_type": "output.transcript.stop", "transcript_id": "u"})
    trace.usage = {
        "total_input_tokens": 80,
        "total_output_tokens": 90,
        "total_thought_tokens": 10,
        "total_cached_tokens": 12,
    }
    trace.close()
    assert said == [("user", "one two"), ("assistant", "aha")]
    span = tracer.start_span.return_value
    span.end.assert_called_once()
    span.set_attribute.assert_any_call("llm.token_count.prompt", 80)
    span.set_attribute.assert_any_call("llm.token_count.completion", 100)
    span.set_attribute.assert_any_call("llm.token_count.prompt_details.cache_read", 12)


def test_audio_continues_during_tool_execution(monkeypatch):
    import threading

    speaking = threading.Event()
    started = threading.Event()
    audio = b"\x00\x01" * 960

    def dispatch(session, name, args):
        assert name == "get_account" and args == {}
        started.set()
        assert speaking.wait(2)
        return {"error": "verify first"}

    monkeypatch.setattr(duplex, "dispatch", dispatch)

    class Actor:
        async def receive_bytes(self):
            if ws.finished.is_set():
                raise WebSocketDisconnect()
            await asyncio.sleep(0.005)
            return bytes(960)

        async def send_bytes(self, data):
            assert data == audio and started.is_set()
            speaking.set()

    class Vendor:
        def __init__(self):
            self.frames = asyncio.Queue()
            self.finished = asyncio.Event()
            self.sent = []

        async def send(self, raw):
            event = json.loads(raw)
            self.sent.append(event["event_type"])
            if event["event_type"] == "interaction.create":
                self.frames.put_nowait({"event_type": "interaction.created"})
                self.frames.put_nowait(
                    {
                        "event_type": "function_call",
                        "call_id": "abc",
                        "name": "get_account",
                        "arguments": {},
                    }
                )
            elif event["event_type"] == "input.audio.append":
                assert base64.b64decode(event["data"]) == bytes(3200)
                if started.is_set() and not speaking.is_set():
                    self.frames.put_nowait(
                        {
                            "event_type": "output.audio.append",
                            "data": base64.b64encode(audio).decode(),
                        }
                    )
            elif event["event_type"] == "function_result":
                assert event == {
                    "event_type": "function_result",
                    "call_id": "abc",
                    "name": "get_account",
                    "is_error": True,
                    "result": {"error": "verify first"},
                }
                self.finished.set()
            elif event["event_type"] == "interaction.complete":
                self.frames.put_nowait(
                    {
                        "event_type": "interaction.completed",
                        "usage": {"total_audio_seconds": 1},
                    }
                )

        async def recv(self):
            return json.dumps(await self.frames.get())

    ws = Vendor()
    asyncio.run(asyncio.wait_for(duplex.run(Actor(), ws), 4))
    assert ws.sent[0] == "interaction.create"
    assert ws.sent[-1] == "interaction.complete"
    assert ws.sent.count("function_result") == 1


@pytest.mark.parametrize("connected", [True, False])
def test_api_failure_is_visible(connected):
    from unittest.mock import AsyncMock

    ws = AsyncMock()
    replies = [{"event_type": "interaction.created"}] if connected else []
    replies.append({"event_type": "error", "error": {"code": "quota_exceeded"}})
    ws.recv.side_effect = [json.dumps(event) for event in replies]

    class SilentActor:
        async def receive_bytes(self):
            await asyncio.Event().wait()

    with pytest.raises(RuntimeError, match="quota_exceeded"):
        asyncio.run(asyncio.wait_for(duplex.run(SilentActor(), ws), 3))
    assert ws.send.await_count == 1


def test_finalization_timeout_preserves_meter_and_surfaces_error(monkeypatch):
    usage = {"total_audio_seconds": 18, "total_input_tokens": 900}
    trace = Mock()
    monkeypatch.setattr(duplex, "DuplexTrace", lambda config, log: trace)
    metered = asyncio.Event()
    frames = asyncio.Queue()

    class Vendor:
        async def send(self, raw):
            kind = json.loads(raw)["event_type"]
            if kind == "interaction.create":
                frames.put_nowait({"event_type": "interaction.created"})
                frames.put_nowait(
                    {"event_type": "interaction.status_update", "usage": usage}
                )
            else:
                assert kind == "interaction.complete"
                frames.put_nowait(None)

        async def recv(self):
            frame = await frames.get()
            if frame is None:
                raise TimeoutError("completion not acknowledged")
            if "usage" in frame:
                metered.set()
            return json.dumps(frame)

    class Actor:
        async def receive_bytes(self):
            await metered.wait()
            raise WebSocketDisconnect()

    with pytest.raises(TimeoutError, match="completion not acknowledged"):
        asyncio.run(asyncio.wait_for(duplex.run(Actor(), Vendor()), 3))
    assert trace.usage == usage
    trace.close.assert_called_once()
