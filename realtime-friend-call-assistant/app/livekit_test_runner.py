#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import logging
import os
import time

from dotenv import load_dotenv

from app.audio_pipeline import AudioPipeline
from app.livekit_bridge import LiveKitBridge
from app.turn_manager import TurnManager
from app.providers import openai_stream_reply


class StubSTT:
    async def feed_and_maybe_finalize(self, _pcm: bytes, _sr: int):
        return None


class OpenAILLM:
    async def stream_reply(self, user_text: str):
        async for c in openai_stream_reply(user_text, memory=[], mode="chat"):
            yield c


class StubTTS:
    async def stream_pcm(self, _text: str):
        if False:
            yield b"", 16000, 1


class SimpleChunker:
    def iter_chunks(self, text: str, min_words: int = 6, max_words: int = 12):
        words = (text or "").split()
        i = 0
        while i < len(words):
            j = min(i + max_words, len(words))
            if j - i < min_words and j < len(words):
                j = min(i + min_words, len(words))
            yield " ".join(words[i:j])
            i = j


async def fps_logger(bridge: LiveKitBridge):
    prev = 0
    while True:
        await asyncio.sleep(5)
        sig = await bridge.get_runtime_signals()
        cur = sig.get("outbound_frames_count", 0)
        fps = (cur - prev) / 5.0
        prev = cur
        logging.getLogger("livekit-test").info(f"FPS_5S value={fps:.1f} total_frames={cur}")


def print_human_feel_smoke_steps():
    print("\n=== HUMAN FEEL SMOKE TEST STEPS ===")
    print("1) Interrupt mid-sentence")
    print("2) Rapid topic change")
    print("3) 3-5s silence after assistant question")
    print("4) Short fragments: 'busy', 'later', 'not now'")
    print("Look for logs:")
    print("- TURN_STAGE ... stt_final_ok")
    print("- TURN_STAGE ... llm_first_chunk_ok")
    print("- TURN_STAGE ... outbound_frame_published")
    print("- TURN_STAGE ... frame_buffer_flush_on_barge_in")
    print("- PUBLISH_GAP_WARN (should be low)")


async def main():
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("livekit-test")

    ws_url = os.getenv("LIVEKIT_WS_URL", "")
    token = os.getenv("LIVEKIT_TEST_TOKEN", "")
    room_rate = int(os.getenv("ROOM_TARGET_RATE", "48000"))
    channels = int(os.getenv("AUDIO_CHANNELS", "1"))
    stt_rate = int(os.getenv("STT_TARGET_RATE", "16000"))
    duration_sec = int(os.getenv("TEST_DURATION_SEC", "300"))
    barge_in_marker = os.getenv("BARGE_IN_TEST_RESULT", "pending")

    # production-block thresholds (configurable)
    min_avg_fps = float(os.getenv("MIN_AVG_FPS", "45"))
    max_publish_gap_ms_th = float(os.getenv("MAX_PUBLISH_GAP_MS", "100"))
    max_gap_warn_count_th = int(os.getenv("MAX_GAP_WARN_COUNT", "5"))
    max_keepalive_count_th = int(os.getenv("MAX_KEEPALIVE_COUNT", "3"))
    require_sip_participant = os.getenv("REQUIRE_SIP_PARTICIPANT", "false").strip().lower() in {"1", "true", "yes"}

    if not ws_url or not token:
        raise SystemExit("Missing LIVEKIT_WS_URL or LIVEKIT_TEST_TOKEN")

    bridge = LiveKitBridge(ws_url=ws_url, token=token, room_rate=room_rate, channels=channels, stt_rate=stt_rate)

    tm = None
    pipeline = None

    async def _emit_keepalive(tok: int):
        await pipeline.emit_keepalive(tok)

    tm = TurnManager(call_key="livekit-test", emit_keepalive=_emit_keepalive)
    pipeline = AudioPipeline(
        stt_client=StubSTT(),
        llm_client=OpenAILLM(),
        tts_client=StubTTS(),
        chunker=SimpleChunker(),
        turn_manager=tm,
        bridge=bridge,
        logger=log,
        stt_rate=stt_rate,
        room_rate=room_rate,
        channels=channels,
    )

    async def _on_inbound(pcm: bytes, sr: int, ch: int):
        await pipeline.push_inbound_frame(pcm, sr, ch)

    bridge.on_inbound_frame = _on_inbound

    await bridge.connect()
    log.info("TURN_STAGE stage=outbound_track_published_ok")

    run_task = asyncio.create_task(pipeline.run())
    fps_task = asyncio.create_task(fps_logger(bridge))

    print_human_feel_smoke_steps()
    print("\nResiliency mode envs:")
    print(f"TEST_NO_LLM={os.getenv('TEST_NO_LLM','false')}")
    print(f"TEST_LOW_API={os.getenv('TEST_LOW_API','false')}")
    print(f"LLM_MAX_TOKENS={os.getenv('LLM_MAX_TOKENS','60')}")
    print(f"LLM_COOLDOWN_MS={os.getenv('LLM_COOLDOWN_MS','2000')}")
    print(f"\nRunning LiveKit-only validation for {duration_sec}s...\n")

    started = time.time()
    try:
        await asyncio.sleep(duration_sec)
    finally:
        run_task.cancel()
        fps_task.cancel()
        await bridge.close()

    sig = await bridge.get_runtime_signals()
    stats = pipeline.get_stats()

    inbound_stt_final_count = stats.get("inbound_stt_final_count", 0)
    outbound_frames_count = sig.get("outbound_frames_count", 0)
    avg_outbound_fps = sig.get("average_outbound_fps", 0.0)
    max_publish_gap_ms = sig.get("max_publish_gap_ms", 0.0)
    gap_warn_count = sig.get("publish_gap_warn_count", 0)
    sip_participant_present = bool(sig.get("sip_participant_present_ok", False))
    watchdog_keepalive_count = stats.get("watchdog_keepalive_count", 0)

    fps_ok = avg_outbound_fps >= min_avg_fps if outbound_frames_count > 0 else False
    gap_ok = max_publish_gap_ms <= max_publish_gap_ms_th if outbound_frames_count > 0 else False

    print("\n=== LIVEKIT 5-MIN SUMMARY ===")
    print(f"inbound_stt_final_count={inbound_stt_final_count}")
    print(f"outbound_frames_count={outbound_frames_count}")
    print(f"average_outbound_fps={avg_outbound_fps:.2f} (target ~50 fps for 20ms)")
    print(f"max_publish_gap_ms={max_publish_gap_ms:.1f} (warn if >100)")
    print(f"watchdog_keepalive_count={watchdog_keepalive_count}")
    print(f"barge_in_test_result={barge_in_marker}")

    fail_reasons = []
    if outbound_frames_count <= 0:
        fail_reasons.append("no_outbound_frames")
    if not fps_ok:
        fail_reasons.append("avg_fps_low")
    if not gap_ok:
        fail_reasons.append("publish_gap_too_high")
    if gap_warn_count > max_gap_warn_count_th:
        fail_reasons.append("too_many_gap_warns")
    if watchdog_keepalive_count > max_keepalive_count_th:
        fail_reasons.append("too_many_keepalives")
    if require_sip_participant and not sip_participant_present:
        fail_reasons.append("sip_participant_missing")

    overall = "PASS" if len(fail_reasons) == 0 else "FAIL"
    blocked_for_prod = "true" if len(fail_reasons) > 0 else "false"

    print(f"READINESS={overall}")
    print(f"BLOCKED_FOR_PROD={blocked_for_prod}")
    print(
        "THRESHOLD_REPORT "
        f"min_avg_fps={min_avg_fps} "
        f"max_publish_gap_ms={max_publish_gap_ms_th} "
        f"max_gap_warn_count={max_gap_warn_count_th} "
        f"max_keepalive_count={max_keepalive_count_th} "
        f"require_sip_participant={str(require_sip_participant).lower()} "
        f"actual_avg_fps={avg_outbound_fps:.2f} "
        f"actual_max_publish_gap_ms={max_publish_gap_ms:.1f} "
        f"actual_gap_warn_count={gap_warn_count} "
        f"actual_keepalive_count={watchdog_keepalive_count} "
        f"actual_sip_participant={str(sip_participant_present).lower()}"
    )
    if fail_reasons:
        print("REASONS=" + ",".join(fail_reasons))


if __name__ == "__main__":
    asyncio.run(main())
