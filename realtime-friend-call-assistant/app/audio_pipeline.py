from __future__ import annotations

import audioop
import asyncio
import itertools
import os
import time
from typing import Optional

from .audio_frameizer import AudioFrameizer


class AudioPipeline:
    """Single speaking loop per turn; no per-chunk task spawning."""

    def __init__(self, stt_client, llm_client, tts_client, chunker, turn_manager, bridge, logger,
                 stt_rate: int = 16000, room_rate: int = 48000, channels: int = 1):
        self.stt = stt_client
        self.llm = llm_client
        self.tts = tts_client
        self.chunker = chunker
        self.tm = turn_manager
        self.bridge = bridge
        self.log = logger
        self.stt_rate = stt_rate
        self.room_rate = room_rate
        self.channels = channels
        self.frame_ms = int(os.getenv("AUDIO_FRAME_MS", "20"))
        if self.frame_ms < 10 or self.frame_ms > 30:
            raise ValueError("AUDIO_FRAME_MS must be between 10 and 30")
        self.frameizer = AudioFrameizer(sample_rate=self.room_rate, channels=self.channels, frame_ms=self.frame_ms)
        self.in_q: asyncio.Queue = asyncio.Queue(maxsize=4000)
        self.stats = {
            "inbound_stt_final_count": 0,
            "watchdog_keepalive_count": 0,
        }

        # test resiliency modes
        self.test_no_llm = os.getenv("TEST_NO_LLM", "false").strip().lower() in {"1", "true", "yes"}
        self.test_low_api = os.getenv("TEST_LOW_API", "false").strip().lower() in {"1", "true", "yes"}
        self.llm_cooldown_ms = int(os.getenv("LLM_COOLDOWN_MS", "2000"))
        self.llm_max_tokens = int(os.getenv("LLM_MAX_TOKENS", "60"))
        self._last_llm_ts = 0.0
        self._llm_backoff_until = 0.0
        self._fallback_cycle = itertools.cycle(["Got it.", "Okay.", "One sec."])

        if self.test_no_llm:
            self.log.info("NO_LLM_MODE_ACTIVE")
        if self.test_low_api:
            self.log.info("LOW_API_MODE_ACTIVE")

    async def push_inbound_frame(self, pcm16: bytes, sample_rate: int, channels: int):
        await self.in_q.put((pcm16, sample_rate, channels))

    async def handle_barge_in(self):
        self.tm.barge_in()
        self.frameizer.clear()
        await self.bridge.clear_outbound()
        self.log.info("TURN_STAGE stage=frame_buffer_flush_on_barge_in")

    async def run(self):
        """Pipeline worker loop. Feed STT; on final utterance run one turn."""
        while True:
            pcm16, sr, ch = await self.in_q.get()
            mono, norm_sr = self._normalize_inbound(pcm16, sr, ch)

            final_text: Optional[str] = await self.stt.feed_and_maybe_finalize(mono, norm_sr)
            if not final_text:
                continue

            # IMPORTANT token ordering fix: new_turn before on_user_stop
            turn_id, token = self.tm.new_turn()
            self.tm.on_user_stop()
            self.tm.s.t_stt_final = time.time()
            self.stats["inbound_stt_final_count"] += 1
            self.log.info(f"TURN_STAGE turn_id={turn_id} stage=stt_final_ok")

            self.tm.s.llm_task = asyncio.create_task(self._execute_turn(turn_id, token, final_text))

    async def _execute_turn(self, turn_id: int, token: int, user_text: str):
        now = time.time()

        # log backoff end once
        if self._llm_backoff_until > 0 and now >= self._llm_backoff_until:
            self.log.info("LLM_BACKOFF_END")
            self._llm_backoff_until = 0.0

        # hard backoff window after rate-limit
        if now < self._llm_backoff_until:
            await self._speak_chunk(turn_id, token, "Okay.")
            return

        # full no-llm mode
        if self.test_no_llm:
            await self._speak_chunk(turn_id, token, next(self._fallback_cycle))
            return

        # low-api cooldown gate
        if self.test_low_api and ((now - self._last_llm_ts) * 1000.0) < self.llm_cooldown_ms:
            await self._speak_chunk(turn_id, token, "Okay.")
            return

        first_llm = False
        emitted_sentence = False

        try:
            self._last_llm_ts = time.time()
            async for llm_delta in self.llm.stream_reply(user_text):
                if not self.tm.is_token_valid(token):
                    return

                if not first_llm:
                    first_llm = True
                    self.tm.s.t_llm_first_chunk = time.time()
                    self.log.info(f"TURN_STAGE turn_id={turn_id} stage=llm_first_chunk_ok")

                # low-api mode: single sentence only
                txt = (llm_delta or "").strip()
                if self.test_low_api:
                    if len(txt.split()) > self.llm_max_tokens:
                        txt = " ".join(txt.split()[: self.llm_max_tokens])
                    for stop in [".", "?", "!"]:
                        if stop in txt:
                            txt = txt.split(stop)[0] + stop
                            break

                for spoken_chunk in self.chunker.iter_chunks(txt, min_words=6, max_words=12):
                    if not self.tm.is_token_valid(token):
                        return
                    await self._speak_chunk(turn_id, token, spoken_chunk)
                    if self.test_low_api:
                        emitted_sentence = True
                        break

                if self.test_low_api and emitted_sentence:
                    break

        except Exception as e:
            msg = str(e).lower()
            if "rate limit" in msg or "429" in msg:
                self.log.info("LLM_RATE_LIMIT")
                self.log.info("LLM_BACKOFF_START")
                self._llm_backoff_until = time.time() + 10.0
                await self._speak_chunk(turn_id, token, "Hang on.")
                return
            raise

        sig = await self.bridge.get_runtime_signals()
        if sig.get("outbound_track_published_ok"):
            self.log.info(f"TURN_STAGE turn_id={turn_id} stage=outbound_track_published_ok")
        if sig.get("sip_participant_present_ok"):
            self.log.info(f"TURN_STAGE turn_id={turn_id} stage=sip_participant_present_ok")
        if sig.get("outbound_frames_sent_ok"):
            self.log.info(f"TURN_STAGE turn_id={turn_id} stage=outbound_frames_sent_ok")

    async def _speak_chunk(self, turn_id: int, token: int, text_chunk: str):
        first_tts = True

        async for pcm, src_rate, src_ch in self.tts.stream_pcm(text_chunk):
            if not self.tm.is_token_valid(token):
                self.frameizer.clear()
                await self.bridge.clear_outbound()
                self.log.info(f"TURN_STAGE turn_id={turn_id} stage=frame_buffer_flush_on_barge_in")
                return

            if first_tts:
                first_tts = False
                self.tm.s.t_tts_first_audio = time.time()
                self.log.info(f"TURN_STAGE turn_id={turn_id} stage=tts_first_audio_ok")

            out_pcm = self._to_room_rate(pcm, src_rate, src_ch)
            frames = self.frameizer.push(out_pcm)
            for idx, frame in enumerate(frames, start=1):
                if not self.tm.is_token_valid(token):
                    self.frameizer.clear()
                    await self.bridge.clear_outbound()
                    self.log.info(f"TURN_STAGE turn_id={turn_id} stage=frame_buffer_flush_on_barge_in")
                    return
                await self.bridge.publish_pcm16(frame, self.room_rate, self.channels)
                self.log.info(f"TURN_STAGE turn_id={turn_id} stage=outbound_frame_published count={idx} frame_ms={self.frame_ms}")

                if self.tm.s.t_outbound_frames_sent <= 0:
                    self.tm.s.t_outbound_frames_sent = time.time()
                    self.log.info(f"TURN_STAGE turn_id={turn_id} stage=outbound_frames_sent_ok")

        # flush partial at chunk end
        tail = self.frameizer.flush_partial()
        if tail and self.tm.is_token_valid(token):
            await self.bridge.publish_pcm16(tail, self.room_rate, self.channels)
            self.log.info(f"TURN_STAGE turn_id={turn_id} stage=outbound_frame_published count=tail frame_ms={self.frame_ms}")

    async def emit_keepalive(self, token: int):
        if not self.tm.is_token_valid(token):
            return
        async for pcm, src_rate, src_ch in self.tts.stream_pcm("Okay"):
            if not self.tm.is_token_valid(token):
                self.frameizer.clear()
                await self.bridge.clear_outbound()
                self.log.info("TURN_STAGE stage=frame_buffer_flush_on_barge_in")
                return
            out_pcm = self._to_room_rate(pcm, src_rate, src_ch)
            for frame in self.frameizer.push(out_pcm):
                await self.bridge.publish_pcm16(frame, self.room_rate, self.channels)
                self.log.info(f"TURN_STAGE stage=outbound_frame_published count=keepalive frame_ms={self.frame_ms}")
            tail = self.frameizer.flush_partial()
            if tail:
                await self.bridge.publish_pcm16(tail, self.room_rate, self.channels)
            self.stats["watchdog_keepalive_count"] += 1
            self.log.info("TURN_STAGE stage=watchdog_keepalive_sent")
            break

    def _normalize_inbound(self, pcm16: bytes, sr: int, ch: int):
        data = pcm16
        if ch == 2:
            data = audioop.tomono(data, 2, 0.5, 0.5)
            ch = 1
        if sr != self.stt_rate:
            data, _ = audioop.ratecv(data, 2, ch, sr, self.stt_rate, None)
            sr = self.stt_rate
        return data, sr

    def get_stats(self) -> dict:
        return dict(self.stats)

    def _to_room_rate(self, pcm16: bytes, src_rate: int, src_ch: int) -> bytes:
        data = pcm16
        ch = src_ch
        if ch == 2 and self.channels == 1:
            data = audioop.tomono(data, 2, 0.5, 0.5)
            ch = 1
        elif ch == 1 and self.channels == 2:
            data = audioop.tostereo(data, 2, 1.0, 1.0)
            ch = 2
        if src_rate != self.room_rate:
            data, _ = audioop.ratecv(data, 2, ch, src_rate, self.room_rate, None)
        return data
