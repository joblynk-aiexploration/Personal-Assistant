from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional


@dataclass
class TurnState:
    turn_id: int = 0
    turn_token: int = 0
    interrupted: bool = False

    t_user_stop: float = 0.0
    t_stt_final: float = 0.0
    t_llm_first_chunk: float = 0.0
    t_tts_first_audio: float = 0.0
    t_outbound_frames_sent: float = 0.0

    watchdog_task: Optional[asyncio.Task] = None
    llm_task: Optional[asyncio.Task] = None

    outbound_q: asyncio.Queue = field(default_factory=asyncio.Queue)


class TurnManager:
    def __init__(self, call_key: str, emit_keepalive: Callable[[int], Awaitable[None]]):
        self.call_key = call_key
        self.s = TurnState()
        self.emit_keepalive = emit_keepalive

    def new_turn(self) -> tuple[int, int]:
        self.s.turn_id += 1
        self.s.turn_token += 1
        self.s.interrupted = False
        self.s.t_user_stop = 0
        self.s.t_stt_final = 0
        self.s.t_llm_first_chunk = 0
        self.s.t_tts_first_audio = 0
        self.s.t_outbound_frames_sent = 0
        return self.s.turn_id, self.s.turn_token

    def on_user_stop(self):
        self.s.t_user_stop = time.time()
        self._start_watchdog(self.s.turn_token)

    def is_token_valid(self, token: int) -> bool:
        return token == self.s.turn_token and not self.s.interrupted

    def barge_in(self):
        self.s.interrupted = True
        self.s.turn_token += 1  # invalidate all in-flight tasks
        self.cancel_generation()
        self.flush_outbound()
        self.cancel_watchdog()

    def cancel_generation(self):
        t = self.s.llm_task
        if t and not t.done():
            t.cancel()

    def flush_outbound(self):
        while not self.s.outbound_q.empty():
            try:
                self.s.outbound_q.get_nowait()
            except Exception:
                break

    def cancel_watchdog(self):
        t = self.s.watchdog_task
        if t and not t.done():
            t.cancel()

    def _start_watchdog(self, token: int):
        self.cancel_watchdog()
        self.s.watchdog_task = asyncio.create_task(self._watchdog(token))

    async def _watchdog(self, token: int):
        await asyncio.sleep(1.2)
        if not self.is_token_valid(token):
            return
        if self.s.t_outbound_frames_sent <= 0:
            await self.emit_keepalive(token)
