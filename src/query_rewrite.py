"""query rewriting / expansion. the "real" version uses an LLM via langchain;
the local version expands a few common shorthand patterns."""
from __future__ import annotations

import re

_FIG = re.compile(r"\bfig(?:ure)?\.?\s*(\d+)\b", re.IGNORECASE)
_TBL = re.compile(r"\btab(?:le)?\.?\s*(\d+)\b", re.IGNORECASE)


def expand(query: str) -> list[str]:
    """produce a small set of paraphrases / lexical variants."""
    out = [query]
    m = _FIG.search(query)
    if m:
        out.append(query.replace(m.group(0), f"figure {m.group(1)}"))
    m = _TBL.search(query)
    if m:
        out.append(query.replace(m.group(0), f"table {m.group(1)}"))
    if "?" in query:
        out.append(query.rstrip("?"))
    # de-dup, preserve order
    seen, uniq = set(), []
    for q in out:
        if q not in seen:
            seen.add(q)
            uniq.append(q)
    return uniq
