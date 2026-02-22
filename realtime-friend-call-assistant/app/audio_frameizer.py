from __future__ import annotations


class AudioFrameizer:
    """Buffers PCM16 and yields fixed-duration frames."""

    def __init__(self, sample_rate: int, channels: int, frame_ms: int = 20):
        if frame_ms < 10 or frame_ms > 30:
            raise ValueError("AUDIO_FRAME_MS must be between 10 and 30")
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_ms = frame_ms
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.frame_bytes = self.frame_samples * channels * 2
        self._buf = bytearray()

    def push(self, pcm16: bytes) -> list[bytes]:
        if pcm16:
            self._buf.extend(pcm16)
        out: list[bytes] = []
        while len(self._buf) >= self.frame_bytes:
            out.append(bytes(self._buf[: self.frame_bytes]))
            del self._buf[: self.frame_bytes]
        return out

    def flush_partial(self) -> bytes | None:
        if not self._buf:
            return None
        # Pad trailing partial frame for clean publish at end of chunk
        rem = len(self._buf)
        need = self.frame_bytes - rem
        data = bytes(self._buf) + (b"\x00" * need)
        self._buf.clear()
        return data

    def clear(self):
        self._buf.clear()
