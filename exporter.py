"""
Export generated samples to JSONL (and optionally JSON) files.
Also produces a stats summary file alongside the dataset.
"""

import json
import os
import statistics
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .models import DatasetConfig, GeneratedSample


def _stats_from_samples(samples: List[GeneratedSample]) -> dict:
    """Compute aggregate quality statistics."""
    if not samples:
        return {}

    scored = [s for s in samples if s.quality is not None]
    if not scored:
        return {"scored_samples": 0}

    overall_scores = [s.quality.overall for s in scored]
    coherence_scores = [s.quality.coherence for s in scored]
    diversity_scores = [s.quality.diversity for s in scored]

    difficulty_dist: dict = {}
    for s in samples:
        difficulty_dist[s.difficulty] = difficulty_dist.get(s.difficulty, 0) + 1

    return {
        "total_samples": len(samples),
        "scored_samples": len(scored),
        "quality": {
            "overall": {
                "mean": round(statistics.mean(overall_scores), 4),
                "min": round(min(overall_scores), 4),
                "max": round(max(overall_scores), 4),
                "stdev": round(statistics.stdev(overall_scores), 4) if len(overall_scores) > 1 else 0.0,
            },
            "coherence_mean": round(statistics.mean(coherence_scores), 4),
            "diversity_mean": round(statistics.mean(diversity_scores), 4),
        },
        "difficulty_distribution": difficulty_dist,
    }


def export_jsonl(
    samples: List[GeneratedSample],
    config: DatasetConfig,
    output_dir: str = "output",
    filename: Optional[str] = None,
) -> str:
    """
    Write samples to a .jsonl file (one JSON object per line).

    Also writes a companion *_stats.json file with aggregate metrics.

    Args:
        samples:    List of GeneratedSample objects.
        config:     DatasetConfig used to generate this batch.
        output_dir: Directory to write files into.
        filename:   Override the auto-generated filename.

    Returns:
        Absolute path to the .jsonl file.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_topic = "".join(c if c.isalnum() else "_" for c in config.topic)[:40]
        filename = f"{safe_topic}_{config.format.value}_{timestamp}.jsonl"

    jsonl_path = os.path.join(output_dir, filename)
    stats_path = jsonl_path.replace(".jsonl", "_stats.json")

    # Write JSONL
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_jsonl_dict(), ensure_ascii=False) + "\n")

    # Write stats
    stats = _stats_from_samples(samples)
    stats["config"] = {
        "topic": config.topic,
        "format": config.format.value,
        "count": config.count,
        "difficulty": config.difficulty.value,
        "language": config.language,
        "style": config.style,
        "model": config.model,
    }
    stats["generated_at"] = datetime.now().isoformat()

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    return os.path.abspath(jsonl_path)
