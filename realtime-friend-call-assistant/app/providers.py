from __future__ import annotations

import asyncio
import audioop
import io
import os
import uuid
import wave
from pathlib import Path
from typing import AsyncIterator

import httpx
from openai import OpenAI

DEEPGRAM_API_KEY = (os.getenv("DEEPGRAM_API_KEY") or "").strip()
OPENAI_API_KEY = (os.getenv("OPENAI_API_KEY") or "").strip()
OPENAI_MODEL = (os.getenv("OPENAI_REALTIME_MODEL") or "gpt-4o-mini").strip()
ELEVENLABS_API_KEY = (os.getenv("ELEVENLABS_API_KEY") or "").strip()
ELEVENLABS_VOICE_ID = (os.getenv("ELEVENLABS_VOICE_ID") or "").strip()
ELEVENLABS_STABILITY = float(os.getenv("ELEVENLABS_STABILITY", "0.28"))
ELEVENLABS_STYLE = float(os.getenv("ELEVENLABS_STYLE", "0.25"))
ELEVENLABS_SIMILARITY_BOOST = float(os.getenv("ELEVENLABS_SIMILARITY_BOOST", "0.78"))

AUDIO_DIR = Path("/root/.openclaw/workspace/projects/realtime-friend-call-assistant/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def _mulaw_to_wav_bytes(mulaw_bytes: bytes, sample_rate: int = 8000) -> bytes:
    pcm16 = audioop.ulaw2lin(mulaw_bytes, 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


async def deepgram_transcribe_mulaw(mulaw_audio: bytes) -> str:
    if not DEEPGRAM_API_KEY or not mulaw_audio:
        return ""

    wav_bytes = await asyncio.to_thread(_mulaw_to_wav_bytes, mulaw_audio)
    url = "https://api.deepgram.com/v1/listen?model=nova-2&smart_format=true"
    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "audio/wav",
    }

    async with httpx.AsyncClient(timeout=25) as client:
        r = await client.post(url, headers=headers, content=wav_bytes)
        r.raise_for_status()
        data = r.json()

    try:
        return data["results"]["channels"][0]["alternatives"][0].get("transcript", "").strip()
    except Exception:
        return ""


async def openai_stream_reply(prompt: str, memory: list[str], mode: str = "chat") -> AsyncIterator[str]:
    if not OPENAI_API_KEY:
        yield "Got it."
        yield "Tell me one thing you want to solve first."
        return

    client = OpenAI(api_key=OPENAI_API_KEY)
    mem = "\n".join(f"- {m}" for m in memory[:6]) if memory else "- none"
    messages = [
        {
            "role": "system",
            "content": (
                "You are my personal voice assistant in a live phone conversation. "
                "Hard rules: default 1-2 sentences, max 35 words unless asked for more. "
                "Use contractions and casual phrasing. Never say 'As an AI'. "
                "No formal tone. Avoid lists; if needed, max 3 items spoken naturally. "
                "Ask at most ONE question per turn. "
                "Do not repeat user words unless confirming a detail. "
                "If interrupted or topic changes, immediately stop current answer and pivot. "
                "If unsure, make your best guess and ask one quick check question. "
                "Use this pattern on most turns: quick acknowledgment, one helpful next action, short check-in question or offer to do it now. "
                "Daily behavior: remember goals/tasks, offer lightweight planning, ask first call each day if user wants a quick plan. "
                "End-call behavior: summarize the decision in one sentence and offer the next step. "
                "Personality: warm, calm, slightly playful, never robotic, like a smart friend not support. "
                "Before responding, self-check silently: under 35 words, one question max, one clear next step. "
                "Modes: chat (casual conversation), coach (brief accountability + next step), planner (3-5 schedule blocks), errand (quick decisions/reminders). "
                f"Current mode: {mode}. Stay in this mode until user switches. "
                "Output only words to speak. No labels, bullets, or stage directions."
            ),
        },
        {"role": "user", "content": f"Memory:\n{mem}\n\nUser said: {prompt}"},
    ]

    stream = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=0.7,
        stream=True,
    )

    buf = ""

    def should_flush(text: str) -> bool:
        t = text.strip()
        if not t:
            return False
        words = t.split()
        wc = len(words)
        sentence_count = sum(t.count(x) for x in [".", "?", "!"])

        if sentence_count >= 2:
            return True
        if wc >= 16:
            return True
        if wc >= 8 and any(t.lower().endswith(s) for s in [" and", " but", " so", ",", ";", ":"]):
            return True
        if any(t.endswith(p) for p in [".", "?", "!"]):
            return True
        return False

    for event in stream:
        try:
            delta = event.choices[0].delta.content or ""
        except Exception:
            delta = ""
        if not delta:
            continue
        buf += delta

        if should_flush(buf):
            out = " ".join(buf.strip().split())
            if out:
                yield out
            buf = ""

    if buf.strip():
        yield " ".join(buf.strip().split())

async def elevenlabs_tts_to_file(text: str) -> str | None:
    if not ELEVENLABS_API_KEY or not ELEVENLABS_VOICE_ID or not text.strip():
        return None

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text[:600],
        "model_id": "eleven_turbo_v2_5",
        "voice_settings": {
            "stability": ELEVENLABS_STABILITY,
            "similarity_boost": ELEVENLABS_SIMILARITY_BOOST,
            "style": ELEVENLABS_STYLE,
            "use_speaker_boost": True,
        },
    }

    async with httpx.AsyncClient(timeout=40) as client:
        r = await client.post(url, headers=headers, json=payload)
        if r.status_code >= 300:
            return None
        audio = r.content

    fn = f"reply_{uuid.uuid4().hex}.mp3"
    fp = AUDIO_DIR / fn
    fp.write_bytes(audio)
    return fn
