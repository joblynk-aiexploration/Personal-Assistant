from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from livekit import rtc


@dataclass
class LiveKitSignals:
    outbound_track_published_ok: bool = False
    sip_participant_present_ok: bool = False
    outbound_frames_sent_ok: bool = False
    outbound_frames_count: int = 0


class LiveKitBridge:
    """Minimal working bridge wrapper.

    - Subscribes to inbound remote audio tracks
    - Publishes outbound local audio track via AudioSource.capture_frame
    - Enforces outbound format = (room_rate, channels)
    """

    def __init__(self, ws_url: str, token: str, room_rate: int = 48000, channels: int = 1, stt_rate: int = 16000):
        self.ws_url = ws_url
        self.token = token
        self.room_rate = room_rate
        self.channels = channels
        self.stt_rate = stt_rate

        self.room = rtc.Room()
        self.audio_source: Optional[rtc.AudioSource] = None
        self.local_track: Optional[rtc.LocalAudioTrack] = None

        self.on_inbound_frame: Optional[Callable[[bytes, int, int], Awaitable[None]]] = None
        self._signals = LiveKitSignals()
        self._last_publish_ts: float = 0.0
        self._first_publish_ts: float = 0.0
        self._max_publish_gap_ms: float = 0.0
        self._publish_gap_warn_count: int = 0

    async def connect(self):
        await self.room.connect(self.ws_url, self.token)

        self.audio_source = rtc.AudioSource(self.room_rate, self.channels)
        self.local_track = rtc.LocalAudioTrack.create_audio_track("agent-audio", self.audio_source)
        await self.room.local_participant.publish_track(self.local_track)
        self._signals.outbound_track_published_ok = True

        @self.room.on("track_subscribed")
        def _on_track_subscribed(track, publication, participant):
            # SIP participant signal
            try:
                if getattr(participant, "kind", None) == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                    self._signals.sip_participant_present_ok = True
            except Exception:
                pass

            if isinstance(track, rtc.RemoteAudioTrack):
                asyncio.create_task(self._consume_inbound(track))

    async def _consume_inbound(self, track: rtc.RemoteAudioTrack):
        # Request inbound stream in STT-friendly format when SDK supports it.
        try:
            stream = rtc.AudioStream(track, sample_rate=self.stt_rate, num_channels=1)
        except TypeError:
            # SDK compatibility fallback
            stream = rtc.AudioStream(track)

        async for ev in stream:
            frame = ev.frame
            if self.on_inbound_frame:
                await self.on_inbound_frame(bytes(frame.data), frame.sample_rate, frame.num_channels)

    async def publish_pcm16(self, pcm16: bytes, sample_rate: int, channels: int):
        """Strict format enforcement for outbound audio."""
        if not self.audio_source:
            return
        if sample_rate != self.room_rate or channels != self.channels:
            print(
                f"LIVEKIT_DROP_OUTBOUND_FORMAT_MISMATCH got=({sample_rate},{channels}) "
                f"required=({self.room_rate},{self.channels})"
            )
            return

        import time
        now = time.time()
        if self._last_publish_ts > 0:
            gap_ms = (now - self._last_publish_ts) * 1000.0
            if gap_ms > self._max_publish_gap_ms:
                self._max_publish_gap_ms = gap_ms
            if gap_ms > 100.0:
                self._publish_gap_warn_count += 1
                print(f"PUBLISH_GAP_WARN gap_ms={gap_ms:.1f}")
        else:
            self._first_publish_ts = now
        self._last_publish_ts = now

        frame = rtc.AudioFrame(
            data=pcm16,
            sample_rate=sample_rate,
            num_channels=channels,
            samples_per_channel=len(pcm16) // 2 // channels,
        )
        await self.audio_source.capture_frame(frame)
        self._signals.outbound_frames_count += 1
        self._signals.outbound_frames_sent_ok = self._signals.outbound_frames_count > 0

    async def clear_outbound(self):
        if self.audio_source:
            try:
                self.audio_source.clear_queue()
            except Exception:
                pass

    async def get_runtime_signals(self) -> dict:
        duration = max(0.0, self._last_publish_ts - self._first_publish_ts) if self._first_publish_ts else 0.0
        avg_fps = (self._signals.outbound_frames_count / duration) if duration > 0 else 0.0
        return {
            "outbound_track_published_ok": self._signals.outbound_track_published_ok,
            "sip_participant_present_ok": self._signals.sip_participant_present_ok,
            "outbound_frames_sent_ok": self._signals.outbound_frames_sent_ok,
            "outbound_frames_count": self._signals.outbound_frames_count,
            "average_outbound_fps": avg_fps,
            "max_publish_gap_ms": self._max_publish_gap_ms,
            "publish_gap_warn_count": self._publish_gap_warn_count,
        }

    async def close(self):
        await self.room.disconnect()
