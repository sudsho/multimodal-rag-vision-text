"""tiny in-memory chat session store. enough for the streamlit demo;
swap to redis when the app moves out of toy land."""
from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Turn:
    role: str
    text: str
    ts: float = field(default_factory=time.time)


@dataclass
class Session:
    id: str
    turns: deque[Turn] = field(default_factory=lambda: deque(maxlen=20))


class SessionStore:
    def __init__(self) -> None:
        self._s: dict[str, Session] = {}

    def new(self) -> Session:
        sid = uuid.uuid4().hex[:10]
        s = Session(id=sid)
        self._s[sid] = s
        return s

    def get(self, sid: str) -> Session | None:
        return self._s.get(sid)

    def append(self, sid: str, role: str, text: str) -> None:
        s = self._s.setdefault(sid, Session(id=sid))
        s.turns.append(Turn(role=role, text=text))


STORE = SessionStore()
