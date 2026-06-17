"""
Quality scoring for generated samples.

Two components:
1. LLM-based scoring (coherence, accuracy, difficulty_match) — calls Claude
2. Diversity scoring — computed locally via text overlap
"""

import json
import re
from typing import List

from .models import DatasetConfig, DatasetFormat, GeneratedSample, QualityScore
from .prompts import build_quality_prompt, SYSTEM_PROMPTS


def _extract_text(sample: GeneratedSample) -> str:
    """Extract a flat text representation of a sample for diversity comparison."""
    c = sample.content
    fmt = sample.format
    if fmt == DatasetFormat.QA:
        return f"{c.get('question', '')} {c.get('answer', '')}"
    if fmt == DatasetFormat.INSTRUCTION:
        return f"{c.get('instruction', '')} {c.get('response', '')}"
    if fmt == DatasetFormat.COMPLETION:
        return f"{c.get('prompt', '')} {c.get('completion', '')}"
    if fmt == DatasetFormat.CONVERSATION:
        msgs = c.get("messages", [])
        return " ".join(m.get("content", "") for m in msgs)
    return str(c)


def _jaccard_similarity(a: str, b: str) -> float:
    """Token-level Jaccard similarity between two strings."""
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a and not set_b:
        return 1.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


def compute_diversity_scores(samples: List[GeneratedSample]) -> List[float]:
    """
    For each sample, compute a diversity score relative to all other samples.
    Score = 1 - average_similarity_with_others.

    Returns a list of floats in the same order as `samples`.
    """
    if len(samples) <= 1:
        return [1.0] * len(samples)

    texts = [_extract_text(s) for s in samples]
    scores = []
    for i, text_i in enumerate(texts):
        similarities = [
            _jaccard_similarity(text_i, texts[j])
            for j in range(len(texts))
            if j != i
        ]
        avg_sim = sum(similarities) / len(similarities)
        scores.append(round(1.0 - avg_sim, 4))
    return scores


def _parse_quality_json(raw: str) -> dict:
    """Extract JSON object from raw LLM response, tolerating minor formatting."""
    raw = raw.strip()
    # Strip markdown fences if present
    raw = re.sub(r"```[a-z]*\n?", "", raw).strip("`").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Try to find a {...} block
        match = re.search(r"\{[^{}]+\}", raw)
        if match:
            return json.loads(match.group())
        raise


def score_sample(
    sample: GeneratedSample,
    config: DatasetConfig,
    client,
    diversity: float = 0.8,
) -> QualityScore:
    """
    Score a single sample using the LLM + precomputed diversity score.

    Args:
        sample:    The sample to score.
        config:    Dataset config (for context).
        client:    Anthropic client instance.
        diversity: Precomputed diversity score (0–1).

    Returns:
        QualityScore instance.
    """
    prompt = build_quality_prompt(sample.content, config)

    try:
        response = client.messages.create(
            model=config.model,
            max_tokens=256,
            system=(
                "You are a dataset quality evaluator. "
                "Output only a JSON object with numeric scores between 0.0 and 1.0."
            ),
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text
        scores = _parse_quality_json(raw)

        coherence = float(scores.get("coherence", 0.7))
        accuracy = float(scores.get("accuracy", 0.7))
        difficulty_match = float(scores.get("difficulty_match", 0.7))

        # Clamp to [0, 1]
        coherence = max(0.0, min(1.0, coherence))
        accuracy = max(0.0, min(1.0, accuracy))
        difficulty_match = max(0.0, min(1.0, difficulty_match))

    except Exception:
        # Fallback scores if the quality call fails
        coherence, accuracy, difficulty_match = 0.7, 0.7, 0.7

    return QualityScore(
        coherence=coherence,
        accuracy=accuracy,
        diversity=diversity,
        difficulty_match=difficulty_match,
    )
