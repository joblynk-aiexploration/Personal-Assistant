import asyncio
import base64
import json
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse, Start, Stream

from .memory import (
    get_daily_profile,
    get_memory_bullets,
    mark_daily_prompt_sent,
    save_summary,
    was_daily_prompt_sent,
)
from .providers import deepgram_transcribe_mulaw, elevenlabs_tts_to_file, openai_stream_reply
from .state import TurnState

load_dotenv()
app = FastAPI(title="Realtime Friend Call Assistant")

PUBLIC_BASE_URL = (os.getenv("PUBLIC_BASE_URL") or "").rstrip("/")
ASSISTANT_NAME = os.getenv("ASSISTANT_NAME", "Adam")
ASSISTANT_PROFILE = os.getenv("ASSISTANT_PROFILE", "Warm, friendly, practical.")
TWILIO_ACCOUNT_SID = (os.getenv("TWILIO_ACCOUNT_SID") or "").strip()
TWILIO_AUTH_TOKEN = (os.getenv("TWILIO_AUTH_TOKEN") or "").strip()
VOICE_TRANSPORT = (os.getenv("VOICE_TRANSPORT") or "twilio").strip().lower()  # twilio|livekit

AUDIO_DIR = Path("/root/.openclaw/workspace/projects/realtime-friend-call-assistant/audio")

CALL_STATE: dict[str, TurnState] = defaultdict(lambda: TurnState.LISTENING)
CALL_LAST_REPLY_AT: dict[str, float] = defaultdict(float)
CALL_INTERRUPTED: dict[str, bool] = defaultdict(bool)
TURN_TIMING: dict[str, dict[str, float]] = defaultdict(dict)
CALL_USER_KEY: dict[str, str] = {}
PLAYBACK_QUEUE: dict[str, List[str]] = defaultdict(list)
ENQUEUE_COUNTER: dict[str, int] = defaultdict(int)
WATCHDOG_TASKS: dict[str, asyncio.Task] = {}
KEEPALIVE_AUDIO_URL: str = ""
AUDIO_QUEUES: dict[str, asyncio.Queue] = {}
CALL_WORKERS: dict[str, asyncio.Task] = {}
HEARTBEAT_TASKS: dict[str, asyncio.Task] = {}
TURN_SEQ: dict[str, int] = defaultdict(int)

SESSION_MEMORY: dict[str, dict] = defaultdict(lambda: {
    "mode": "chat",
    "last_user_goal": "",
    "last_assistant_question": "",
    "decisions": [],
    "pending_sensitive": "",
})

ACK_CHOICES = ["Okay.", "Yeah, got it.", "Hmm.", "Alright."]
FAST_ACK_CHOICES = ["Yeah.", "One sec.", "Got it."]
ACK_RATE = float(os.getenv("ACK_RATE", "0.3"))  # 20-40% suggested


def _split_spoken_chunks(text: str, min_w: int = 6, max_w: int = 12) -> List[str]:
    words = (text or "").strip().split()
    if not words:
        return []
    out = []
    i = 0
    n = len(words)
    while i < n:
        j = min(i + max_w, n)
        if j - i < min_w and j < n:
            j = min(i + min_w, n)
        out.append(" ".join(words[i:j]))
        i = j
    return out


def _twilio_client() -> Client | None:
    if not TWILIO_ACCOUNT_SID or not TWILIO_AUTH_TOKEN:
        return None
    return Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)


def _speak_and_resume(call_sid: str, text: str):
    _cancel_watchdog(call_sid)
    client = _twilio_client()
    if not client or not call_sid or not text.strip() or not PUBLIC_BASE_URL:
        return

    ws_url = PUBLIC_BASE_URL.replace("https://", "wss://").replace("http://", "ws://") + "/twilio-stream"
    vr = VoiceResponse()
    start = Start()
    stream = Stream(url=ws_url)
    stream.parameter(name="call_sid", value=call_sid)
    start.append(stream)
    vr.append(start)

    # tiny pacing jitter to sound less robotic
    if random.random() < 0.5:
        vr.pause(length=1)

    vr.say(text[:800], voice="Polly.Matthew", language="en-US")
    vr.pause(length=60)

    try:
        client.calls(call_sid).update(twiml=str(vr))
    except Exception:
        return


def _style_guard(text: str) -> str:
    t = " ".join((text or "").strip().split())
    if not t:
        return t
    t = t.replace("\n", " ")
    # mode/style enforcement: remove list-heavy markers
    for bad in ["1)", "2)", "3)", "- ", "•"]:
        t = t.replace(bad, "")
    words = t.split()
    if len(words) > 35:
        t = " ".join(words[:35])
        if not t.endswith((".", "?", "!")):
            t += "."
    # one-question max
    if t.count("?") > 1:
        t = t[: t.find("?") + 1].strip()
    return t


def _is_sensitive(text: str) -> bool:
    low = (text or "").lower()
    keys = ["password", "passcode", "ssn", "social security", "bank", "card", "api key", "token", "secret"]
    return any(k in low for k in keys)


def _enforce_one_clarifier(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return t
    q_count = t.count("?")
    if q_count <= 1:
        return t
    first_q = t.find("?")
    if first_q == -1:
        return t
    return t[: first_q + 1].strip()


def _log_turn_timing(call_sid: str):
    t = TURN_TIMING.get(call_sid, {})
    if not t:
        return
    def ms(a: str, b: str) -> int | None:
        if a in t and b in t:
            return int((t[b] - t[a]) * 1000)
        return None

    metrics = {
        "stop_to_stt_final_ms": ms("t_user_stop", "t_stt_final"),
        "stop_to_llm_first_token_ms": ms("t_user_stop", "t_llm_first_token"),
        "stop_to_tts_first_audio_out_ms": ms("t_user_stop", "t_tts_first_audio_out"),
        "stop_to_audio_play_ms": ms("t_user_stop", "t_audio_play"),
    }
    print(f"TURN_TIMING call_sid={call_sid} metrics={metrics}")


def _stop_playback_and_listen(call_sid: str):
    client = _twilio_client()
    if not client or not call_sid or not PUBLIC_BASE_URL:
        return
    ws_url = PUBLIC_BASE_URL.replace("https://", "wss://").replace("http://", "ws://") + "/twilio-stream"
    vr = VoiceResponse()
    start = Start()
    stream = Stream(url=ws_url)
    stream.parameter(name="call_sid", value=call_sid)
    start.append(stream)
    vr.append(start)
    vr.pause(length=60)
    try:
        client.calls(call_sid).update(twiml=str(vr))
    except Exception:
        return


def _cancel_watchdog(call_sid: str):
    t = WATCHDOG_TASKS.pop(call_sid, None)
    if t and not t.done():
        t.cancel()


def _enqueue_audio(call_sid: str, audio_file: str):
    if not call_sid or not audio_file or not PUBLIC_BASE_URL:
        return
    PLAYBACK_QUEUE[call_sid].append(f"{PUBLIC_BASE_URL}/audio/{audio_file}")
    ENQUEUE_COUNTER[call_sid] += 1
    _cancel_watchdog(call_sid)


async def _watchdog_keepalive(call_sid: str, expected_counter: int):
    await asyncio.sleep(1.2)
    if ENQUEUE_COUNTER.get(call_sid, 0) != expected_counter:
        return
    # No audio enqueued in time -> enqueue short keepalive
    if KEEPALIVE_AUDIO_URL:
        PLAYBACK_QUEUE[call_sid].append(KEEPALIVE_AUDIO_URL)
        ENQUEUE_COUNTER[call_sid] += 1
        print(f"WATCHDOG_KEEPALIVE_ENQUEUED call_sid={call_sid} q={len(PLAYBACK_QUEUE.get(call_sid, []))}")


def _start_watchdog(call_sid: str):
    _cancel_watchdog(call_sid)
    WATCHDOG_TASKS[call_sid] = asyncio.create_task(
        _watchdog_keepalive(call_sid, ENQUEUE_COUNTER.get(call_sid, 0))
    )


@app.on_event("startup")
async def _startup_keepalive():
    global KEEPALIVE_AUDIO_URL
    keep_fp = AUDIO_DIR / "keepalive.mp3"
    if not keep_fp.exists():
        try:
            fn = await elevenlabs_tts_to_file("Got it.")
            if fn:
                shutil.copyfile(AUDIO_DIR / fn, keep_fp)
        except Exception:
            pass
    if keep_fp.exists() and PUBLIC_BASE_URL:
        KEEPALIVE_AUDIO_URL = f"{PUBLIC_BASE_URL}/audio/keepalive.mp3"


@app.get("/audio/{name}")
def audio_file(name: str):
    fp = AUDIO_DIR / name
    if not fp.exists():
        return Response(status_code=404)
    return FileResponse(fp, media_type="audio/mpeg")


@app.post("/twilio/voice")
async def twilio_voice(request: Request):
    form = await request.form()
    call_sid = (form.get("CallSid") or "").strip()
    from_number = (form.get("From") or "").strip()
    user_key = from_number or call_sid or "default"
    if call_sid:
        CALL_USER_KEY[call_sid] = user_key

    # Feature flag: when livekit transport is primary, keep this webhook as rollback fallback only.
    if VOICE_TRANSPORT == "livekit":
        vr = VoiceResponse()
        vr.say(
            "Please hold while we connect your call.",
            voice="Polly.Matthew",
            language="en-US",
        )
        vr.pause(length=5)
        return Response(content=str(vr), media_type="application/xml")

    ws_url = PUBLIC_BASE_URL.replace("https://", "wss://").replace("http://", "ws://") + "/twilio-stream"

    daily_prompt = ""
    if not was_daily_prompt_sent(user_key):
        daily_prompt = " Want a quick plan for today?"
        mark_daily_prompt_sent(user_key)

    vr = VoiceResponse()
    start = Start()
    stream = Stream(url=ws_url)
    if call_sid:
        stream.parameter(name="call_sid", value=call_sid)
    start.append(stream)
    vr.append(start)
    vr.say(
        f"Hey, this is {ASSISTANT_NAME}. I am here with you. Tell me what you need, and we will figure it out together.{daily_prompt}",
        voice="Polly.Matthew",
        language="en-US",
    )
    vr.redirect(f"{PUBLIC_BASE_URL}/twilio/next?call_sid={call_sid}", method="POST")
    return Response(content=str(vr), media_type="application/xml")


@app.post("/twilio/next")
async def twilio_next(request: Request):
    form = await request.form()
    call_sid = (request.query_params.get("call_sid") or form.get("CallSid") or "").strip()

    vr = VoiceResponse()
    action = "pause"
    if call_sid and PLAYBACK_QUEUE.get(call_sid):
        audio_url = PLAYBACK_QUEUE[call_sid].pop(0)
        vr.play(audio_url)
        action = "play"
    else:
        vr.pause(length=1)
    vr.redirect(f"{PUBLIC_BASE_URL}/twilio/next?call_sid={call_sid}", method="POST")
    print(f"TURN_STAGE call_sid={call_sid} turn_id={TURN_SEQ.get(call_sid,0)} stage=twiml_served_ok action={action} q={len(PLAYBACK_QUEUE.get(call_sid, []))}")
    return Response(content=str(vr), media_type="application/xml")


async def _call_worker(call_sid: str, user_key: str, q: asyncio.Queue):
    audio_buf = bytearray()
    chunk_count = 0

    while True:
        item = await q.get()
        if item is None:
            break

        mulaw = item
        audio_buf.extend(mulaw)
        chunk_count += 1
        CALL_STATE[call_sid] = TurnState.USER_SPEAKING

        if chunk_count < 120:
            continue

        now = time.time()
        if now - CALL_LAST_REPLY_AT[call_sid] < 2.0:
            audio_buf.clear()
            chunk_count = 0
            continue

        TURN_SEQ[call_sid] += 1
        turn_id = TURN_SEQ[call_sid]
        TURN_TIMING[call_sid]["t_user_stop"] = time.time()
        print(f"TURN_STAGE call_sid={call_sid} turn_id={turn_id} stage=user_stop")
        _start_watchdog(call_sid)
        transcript = await deepgram_transcribe_mulaw(bytes(audio_buf))
        TURN_TIMING[call_sid]["t_stt_final"] = time.time()
        print(f"TURN_STAGE call_sid={call_sid} turn_id={turn_id} stage=stt_final transcript_len={len(transcript)}")
        audio_buf.clear()
        chunk_count = 0

        if not transcript:
            continue

        CALL_STATE[call_sid] = TurnState.THINKING
        memory = get_memory_bullets(user_key, limit=5)
        daily = get_daily_profile(user_key)
        sm = SESSION_MEMORY[call_sid]

        low = transcript.lower()
        switched_to = ""
        if "switch to planner" in low:
            sm["mode"] = "planner"; switched_to = "planner"
        elif "switch to coach" in low:
            sm["mode"] = "coach"; switched_to = "coach"
        elif "switch to errand" in low:
            sm["mode"] = "errand"; switched_to = "errand"
        elif "switch to chat" in low:
            sm["mode"] = "chat"; switched_to = "chat"

        if sm.get("pending_sensitive") and low in {"yes", "yeah", "yep", "sure", "ok", "okay"}:
            save_summary(user_key, f"User approved memory: {sm['pending_sensitive'][:220]}")
            sm["pending_sensitive"] = ""

        if "goal" in low:
            sm["last_user_goal"] = transcript[:220]
        if "decide" in low or "decision" in low or "should i" in low:
            sm["decisions"] = (sm.get("decisions", []) + [transcript[:180]])[-5:]

        prompt = (
            f"Assistant profile: {ASSISTANT_PROFILE}\n"
            f"Daily profile: {daily}\n"
            f"Session memory: {sm}\n"
            f"User said: {transcript}\n"
            "Respond in short, natural spoken chunks."
        )

        CALL_STATE[call_sid] = TurnState.ASSISTANT_SPEAKING
        CALL_INTERRUPTED[call_sid] = False

        if switched_to:
            TURN_TIMING[call_sid]["t_llm_first_token"] = time.time()
            print(f"TURN_STAGE call_sid={call_sid} turn_id={turn_id} stage=llm_first_token")
            reply = f"Got it. Switched to {switched_to} mode. Want to continue now?"
        else:
            parts: list[str] = []
            first_token_marked = False
            sent_keepalive = False
            async for chunk in openai_stream_reply(prompt, memory, mode=sm.get("mode", "chat")):
                if CALL_INTERRUPTED[call_sid]:
                    break
                if not first_token_marked:
                    TURN_TIMING[call_sid]["t_llm_first_token"] = time.time()
                    print(f"TURN_STAGE call_sid={call_sid} turn_id={turn_id} stage=llm_first_token")
                    first_token_marked = True
                if not sent_keepalive and (time.time() - TURN_TIMING[call_sid].get("t_user_stop", time.time())) > 1.2:
                    _speak_and_resume(call_sid, random.choice(FAST_ACK_CHOICES))
                    sent_keepalive = True
                c = chunk.strip()
                if c:
                    parts.append(c)
                if len(" ".join(parts)) > 220:
                    break
            if CALL_INTERRUPTED[call_sid]:
                CALL_STATE[call_sid] = TurnState.LISTENING
                continue
            reply = " ".join(parts).strip() or "Got it. What feels most urgent right now?"

        reply = _enforce_one_clarifier(reply)
        if "?" not in reply and any(k in low for k in ["tomorrow", "morning", "afternoon", "evening", "later"]):
            reply = _enforce_one_clarifier(f"{reply} I'm going to assume you mean tomorrow morning. Is that right?")

        if CALL_INTERRUPTED[call_sid]:
            CALL_STATE[call_sid] = TurnState.LISTENING
            continue

        if _is_sensitive(transcript):
            sm["pending_sensitive"] = transcript[:220]
            reply = "Want me to remember that?"

        if any(x in low for x in ["bye", "goodbye", "end call", "that's all", "thats all"]):
            reply = "Before we wrap, your decision is captured. Want me to remind you later?"

        if "t_user_stop" in TURN_TIMING[call_sid]:
            elapsed = time.time() - TURN_TIMING[call_sid]["t_user_stop"]
            if elapsed > 1.2 and not reply.lower().startswith(("yeah", "one sec", "got it")):
                reply = f"{random.choice(FAST_ACK_CHOICES)} {reply}".strip()

        reply = _style_guard(reply)
        if "?" in reply:
            SESSION_MEMORY[call_sid]["last_assistant_question"] = reply[:220]
        if random.random() < ACK_RATE:
            ack = random.choice(ACK_CHOICES)
            if not reply.lower().startswith(tuple(a.lower() for a in ACK_CHOICES + FAST_ACK_CHOICES)):
                reply = f"{ack} {reply}".strip()

        if not _is_sensitive(transcript):
            save_summary(user_key, f"User: {transcript[:220]} | Assistant: {reply[:220]}")

        await asyncio.sleep(random.uniform(0.15, 0.45))
        chunks = _split_spoken_chunks(reply, 6, 12) or [reply]
        first = chunks[0]
        rest = " ".join(chunks[1:]).strip()

        audio_name = await elevenlabs_tts_to_file(first)
        if audio_name:
            TURN_TIMING[call_sid]["t_tts_first_audio_out"] = time.time()
            print(f"TURN_STAGE call_sid={call_sid} turn_id={turn_id} stage=tts_first_audio_out")
            _enqueue_audio(call_sid, audio_name)
            TURN_TIMING[call_sid]["t_audio_play"] = time.time()
            print(f"TURN_STAGE call_sid={call_sid} turn_id={turn_id} stage=audio_enqueued")
        else:
            _speak_and_resume(call_sid, first)
            TURN_TIMING[call_sid]["t_tts_first_audio_out"] = time.time()
            TURN_TIMING[call_sid]["t_audio_play"] = time.time()
            print(f"TURN_STAGE call_sid={call_sid} turn_id={turn_id} stage=fallback_say")

        if rest and not CALL_INTERRUPTED[call_sid]:
            await asyncio.sleep(max(0.8, min(2.0, len(first.split()) / 2.8)))
            if not CALL_INTERRUPTED[call_sid]:
                rest_audio = await elevenlabs_tts_to_file(rest)
                if rest_audio:
                    _enqueue_audio(call_sid, rest_audio)
                else:
                    _speak_and_resume(call_sid, rest)

        _log_turn_timing(call_sid)
        CALL_LAST_REPLY_AT[call_sid] = time.time()
        CALL_STATE[call_sid] = TurnState.LISTENING


async def _heartbeat_logger(call_sid: str):
    while True:
        await asyncio.sleep(10)
        print(f"WS_HEARTBEAT call_sid={call_sid} state={CALL_STATE.get(call_sid)} q={len(PLAYBACK_QUEUE.get(call_sid, []))}")


@app.websocket("/twilio-stream")
async def twilio_stream(ws: WebSocket):
    await ws.accept()
    call_sid = "unknown"
    user_key = "default"

    if VOICE_TRANSPORT == "livekit":
        # Twilio media stream path disabled when livekit is primary.
        await ws.close(code=1000, reason="twilio stream disabled in livekit mode")
        return

    try:
        while True:
            raw = await ws.receive_text()
            evt = json.loads(raw)
            e = evt.get("event")

            if e == "start":
                call_sid = evt.get("start", {}).get("callSid", "unknown")
                user_key = CALL_USER_KEY.get(call_sid, call_sid)
                CALL_STATE[call_sid] = TurnState.LISTENING
                CALL_INTERRUPTED[call_sid] = False
                TURN_TIMING[call_sid] = {}
                PLAYBACK_QUEUE[call_sid] = []
                ENQUEUE_COUNTER[call_sid] = 0
                _cancel_watchdog(call_sid)

                q: asyncio.Queue = asyncio.Queue(maxsize=2000)
                AUDIO_QUEUES[call_sid] = q
                CALL_WORKERS[call_sid] = asyncio.create_task(_call_worker(call_sid, user_key, q))
                HEARTBEAT_TASKS[call_sid] = asyncio.create_task(_heartbeat_logger(call_sid))
                continue

            if e == "media":
                payload = evt.get("media", {}).get("payload", "")
                if not payload:
                    continue
                if CALL_STATE[call_sid] == TurnState.ASSISTANT_SPEAKING:
                    CALL_STATE[call_sid] = TurnState.BARGE_IN
                    CALL_INTERRUPTED[call_sid] = True
                    PLAYBACK_QUEUE[call_sid] = []
                    _stop_playback_and_listen(call_sid)
                try:
                    AUDIO_QUEUES[call_sid].put_nowait(base64.b64decode(payload))
                except Exception:
                    pass
                continue

            if e == "stop":
                CALL_STATE[call_sid] = TurnState.LISTENING
                PLAYBACK_QUEUE[call_sid] = []
                ENQUEUE_COUNTER[call_sid] = 0
                _cancel_watchdog(call_sid)
                q = AUDIO_QUEUES.pop(call_sid, None)
                if q:
                    await q.put(None)
                w = CALL_WORKERS.pop(call_sid, None)
                if w:
                    w.cancel()
                hb = HEARTBEAT_TASKS.pop(call_sid, None)
                if hb:
                    hb.cancel()
                break

    except WebSocketDisconnect as e:
        print(f"WS_CLOSED call_sid={call_sid} code={getattr(e, 'code', None)} reason={getattr(e, 'reason', '')}")
        CALL_STATE[call_sid] = TurnState.LISTENING
        q = AUDIO_QUEUES.pop(call_sid, None)
        if q:
            try:
                await q.put(None)
            except Exception:
                pass
        w = CALL_WORKERS.pop(call_sid, None)
        if w:
            w.cancel()
        hb = HEARTBEAT_TASKS.pop(call_sid, None)
        if hb:
            hb.cancel()


@app.post("/twilio/voicefallback")
async def twilio_voice_fallback(request: Request):
    _ = await request.form()
    vr = VoiceResponse()
    vr.say(
        "I am reconnecting you now. Please stay on the line.",
        voice="Polly.Matthew",
        language="en-US",
    )
    vr.redirect("/twilio/voice", method="POST")
    return Response(content=str(vr), media_type="application/xml")


@app.post("/twilio/vociestatus")
async def twilio_vociestatus(request: Request):
    form = await request.form()
    call_sid = (form.get("CallSid") or "").strip()
    call_status = (form.get("CallStatus") or "").strip()
    if call_sid and call_status:
        if call_status in {"completed", "canceled", "failed", "busy", "no-answer"}:
            CALL_STATE[call_sid] = TurnState.LISTENING
            CALL_INTERRUPTED[call_sid] = False
    return {"ok": True, "call_sid": call_sid, "status": call_status}


@app.get("/health")
def health():
    return {"ok": True, "service": "realtime-friend-call-assistant", "base": PUBLIC_BASE_URL}
