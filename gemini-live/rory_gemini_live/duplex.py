"""Rory over the full-duplex Live Interactions WebSocket.

The actor sends continuous 24 kHz PCM16, including silence, and plays the
return stream at 1x. Neither a tool round nor a transcript boundary pauses it.
"""

import asyncio
import audioop
import base64
import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from loguru import logger
from websockets.asyncio.client import connect

from rory_tools import SCHEMAS, CallSession, dispatch
from rory_tools.prompt import GREETING, load_agent_prompt, today_context
from rory_tools.session import require_credentials

from .duplex_trace import DuplexTrace

ENDPOINT = "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
MODEL = "gemini-live-duplex-1"
AGENT_PROMPT = load_agent_prompt()


def setup():
    return {
        "event_type": "interaction.create",
        "model": MODEL,
        "store": False,
        # Duplex does not accept a text turn to trigger the opening.
        "system_instruction": (
            f"{AGENT_PROMPT}\n\n{today_context()}\n\n"
            f"Greet the caller immediately at connection with exactly: {GREETING}"
        ),
        "tools": [
            {
                "type": "function",
                "name": s.name,
                "description": s.description,
                "parameters": s.parameters(),
            }
            for s in SCHEMAS
        ],
        "generation_config": {
            "speech_config": [{"voice": "Puck", "language": "en-US"}],
            "audio_config": {"input_stream": "audio/pcm;rate=16000"},
        },
    }


def log_speech(role, text):
    speaker = "rory" if role == "assistant" else "caller"
    logger.info("[g->a] {}_said: {}", speaker, text)


async def microphone(actor, ws):
    state = None
    buf = bytearray()
    try:
        while True:
            frame = await actor.receive_bytes()
            pcm, state = audioop.ratecv(frame, 2, 1, 24000, 16000, state)
            buf.extend(pcm)
            if len(buf) >= 3200:  # 100 ms
                await ws.send(
                    json.dumps(
                        {
                            "event_type": "input.audio.append",
                            "data": base64.b64encode(buf).decode(),
                        }
                    )
                )
                buf.clear()
    except WebSocketDisconnect:
        return


async def events(actor, ws, trace, calls):
    while True:
        event = json.loads(await ws.recv())
        kind = event["event_type"]
        if kind == "output.audio.append":
            await actor.send_bytes(base64.b64decode(event["data"]))
        elif kind.startswith("output.transcript."):
            trace.transcript(event)
        elif kind == "function_call":
            trace.flush()
            trace.message("assistant", call=event)
            calls.put_nowait(event)
        elif kind == "interaction.status_update" and "usage" in event:
            trace.usage = event["usage"]
        elif kind == "error":
            raise RuntimeError(f"Duplex APIError: {event['error']}")


async def tools(ws, trace, calls):
    # Keep stateful operations in dispatch order while audio flows both ways.
    session = CallSession()
    while True:
        call = await calls.get()
        name = call["name"]
        result = await asyncio.to_thread(
            dispatch, session, name, call.get("arguments", {})
        )
        logger.info("[g->a] tool {} -> {}", name, json.dumps(result))
        trace.flush()
        trace.message("tool", json.dumps(result), result_id=call["call_id"])
        await ws.send(
            json.dumps(
                {
                    "event_type": "function_result",
                    "call_id": call["call_id"],
                    "name": name,
                    "result": result,
                    "is_error": "error" in result,
                }
            )
        )


async def run(actor, ws):
    config = setup()
    await ws.send(json.dumps(config))
    created = json.loads(await ws.recv())
    if created["event_type"] != "interaction.created":
        raise RuntimeError(f"Duplex APIError: {created}")
    logger.info("[voice] Gemini Live Duplex connected model={} voice=Puck", MODEL)
    trace = DuplexTrace(config, log_speech)
    calls = asyncio.Queue()
    tasks = [
        asyncio.create_task(loop)
        for loop in (
            microphone(actor, ws),
            events(actor, ws, trace, calls),
            tools(ws, trace, calls),
        )
    ]
    try:
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        await ws.send(json.dumps({"event_type": "interaction.complete"}))
        async with asyncio.timeout(5):
            while True:
                event = json.loads(await ws.recv())
                if event["event_type"] == "interaction.completed":
                    trace.usage = event["usage"]
                    break
                if event["event_type"] == "error":
                    raise RuntimeError(f"Duplex APIError: {event['error']}")
    finally:
        trace.close()
        logger.info("[voice] Duplex usage {}", json.dumps(trace.usage))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    require_credentials("GEMINI_API_KEY", "STRIPE_API_KEY")
    yield


app = FastAPI(title="rory-gemini-duplex", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.websocket("/voice")
async def voice(actor: WebSocket):
    await actor.accept()
    async with connect(
        ENDPOINT, additional_headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
    ) as ws:
        await run(actor, ws)
