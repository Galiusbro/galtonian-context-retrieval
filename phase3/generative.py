from __future__ import annotations

from typing import Dict, Sequence


def generate_answers(question: str, contexts: Sequence[str], model=None) -> str:
    """Placeholder generation hook for Phase 3.

    Implementation intentionally left as a stub because generation quality
    evaluation depends on the LLM stack выбранный командой проекта.
    """

    raise NotImplementedError(
        "Attach your preferred LLM here (e.g., OpenAI API, local HF model)."
    )


def evaluate_generation(prediction: str, references: Sequence[str], metrics: Sequence[str]) -> Dict[str, float]:
    """Placeholder: compute generation-level metrics (EM/F1/ROUGE/etc.)."""

    raise NotImplementedError("Implement generation metrics for Phase 3 experiments.")
