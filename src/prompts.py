"""prompt templates for the VLM and the text-only fallback."""
from __future__ import annotations

GROUNDED_QA = """You are a careful research assistant. Answer the question using ONLY the
provided context (text + images). If the answer is not present, say "not in the documents".
Cite source pages inline like [doc:page]. Keep answers under 6 sentences unless asked.

Context:
{context}

Question: {question}
"""

CAPTION_FOR_INDEX = """Describe this figure in 1-2 sentences. Mention chart type, axes,
and any visible numbers. Do not speculate beyond what is shown."""


def build_grounded_prompt(question: str, context: str) -> str:
    return GROUNDED_QA.format(context=context, question=question)
