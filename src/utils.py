"""small utilities. no heavy imports here."""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager


def get_logger(name: str = "mmrag") -> logging.Logger:
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


@contextmanager
def timer(label: str, log=None):
    log = log or get_logger()
    t0 = time.perf_counter()
    yield
    log.info("%s: %.3fs", label, time.perf_counter() - t0)


def batched(seq, n: int):
    buf = []
    for x in seq:
        buf.append(x)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf
