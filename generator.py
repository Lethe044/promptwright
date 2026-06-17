"""
DatasetGenerator — the main entry point for promptwright.

Orchestrates:
  1. Batch generation via Claude API
  2. Parsing and validation of LLM output
  3. Duplicate detection
  4. Quality scoring (LLM + diversity)
  5. Export to JSONL
"""

import json
import random
import re
import time
from typing import List, Optional

import anthropic

from .exporter import export_jsonl
from .models import (
    DatasetConfig,
    DatasetFormat,
    DifficultyLevel,
    GeneratedSample,
)
from .prompts import SYSTEM_PROMPTS, build_user_prompt
from .scorer import compute_diversity_scores, score_sample

# How many samples to request per API call (avoids huge single requests)
BATCH_SIZE = 5

DIFFICULTY_CYCLE = [
    DifficultyLevel.EASY,
    DifficultyLevel.MEDIUM,
    DifficultyLevel.HARD,
]


class DatasetGenerator:
    """
    Generate synthetic datasets from a topic and configuration.

    Usage:
        gen = DatasetGenerator()
        samples = gen.generate(config)
        path = gen.export(samples, config)
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        Args:
            api_key: Anthropic API key. Falls back to ANTHROPIC_API_KEY env var.
        """
        kwargs = {}
        if api_key:
            kwargs["api_key"] = api_key
        self.client = anthropic.Anthropic(**kwargs)

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def generate(
        self,
        config: DatasetConfig,
        score: bool = True,
        deduplicate: bool = True,
        verbose: bool = True,
    ) -> List[GeneratedSample]:
        """
        Generate a dataset according to `config`.

        Args:
            config:      DatasetConfig instance.
            score:       Whether to run quality scoring on each sample.
            deduplicate: Whether to remove near-duplicate samples.
            verbose:     Print progress to stdout.

        Returns:
            List of GeneratedSample objects.
        """
        if verbose:
            print(f"\n[promptwright] Generating {config.count} samples")
            print(f"  Topic      : {config.topic}")
            print(f"  Format     : {config.format.value}")
            print(f"  Difficulty : {config.difficulty.value}")
            print(f"  Language   : {config.language}")
            if config.style:
                print(f"  Style      : {config.style}")
            print()

        raw_samples = self._generate_batches(config, verbose)

        if deduplicate:
            before = len(raw_samples)
            raw_samples = self._deduplicate(raw_samples)
            removed = before - len(raw_samples)
            if verbose and removed:
                print(f"  [dedup] Removed {removed} near-duplicate(s)")

        if score:
            if verbose:
                print(f"  [scoring] Evaluating {len(raw_samples)} samples...")
            raw_samples = self._score_all(raw_samples, config, verbose)

        if verbose:
            scored = [s for s in raw_samples if s.quality]
            if scored:
                avg = sum(s.quality.overall for s in scored) / len(scored)
                print(f"\n  ✓ Done — {len(raw_samples)} samples | avg quality: {avg:.3f}")
            else:
                print(f"\n  ✓ Done — {len(raw_samples)} samples")

        return raw_samples

    def export(
        self,
        samples: List[GeneratedSample],
        config: DatasetConfig,
        output_dir: str = "output",
        filename: Optional[str] = None,
    ) -> str:
        """
        Export samples to JSONL.

        Returns:
            Path to the written .jsonl file.
        """
        path = export_jsonl(samples, config, output_dir=output_dir, filename=filename)
        return path

    # ──────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────

    def _generate_batches(
        self, config: DatasetConfig, verbose: bool
    ) -> List[GeneratedSample]:
        """Split `config.count` into BATCH_SIZE chunks and call the API."""
        samples: List[GeneratedSample] = []
        remaining = config.count
        sample_id = 1
        batch_num = 0

        while remaining > 0:
            batch_size = min(BATCH_SIZE, remaining)
            batch_config = self._config_for_batch(config, batch_num)

            if verbose:
                label = f"batch {batch_num + 1}"
                print(f"  → {label}: requesting {batch_size} sample(s)...", end=" ", flush=True)

            try:
                batch = self._call_api(batch_config, batch_size, sample_id)
                samples.extend(batch)
                sample_id += len(batch)
                remaining -= len(batch)
                if verbose:
                    print(f"got {len(batch)}")
            except Exception as e:
                if verbose:
                    print(f"ERROR: {e}")
                # Exponential backoff on rate limit
                time.sleep(2 ** min(batch_num, 4))

            batch_num += 1
            if remaining > 0:
                time.sleep(0.5)  # polite rate limiting

        return samples

    def _config_for_batch(self, config: DatasetConfig, batch_num: int) -> DatasetConfig:
        """For MIXED difficulty, cycle through difficulties per batch."""
        if config.difficulty != DifficultyLevel.MIXED:
            return config
        difficulty = DIFFICULTY_CYCLE[batch_num % len(DIFFICULTY_CYCLE)]
        return DatasetConfig(
            topic=config.topic,
            format=config.format,
            count=config.count,
            difficulty=difficulty,
            language=config.language,
            style=config.style,
            model=config.model,
            max_tokens=config.max_tokens,
        )

    def _call_api(
        self, config: DatasetConfig, batch_size: int, start_id: int
    ) -> List[GeneratedSample]:
        """Make a single API call and parse the response."""
        system = SYSTEM_PROMPTS[config.format]
        user = build_user_prompt(config, batch_size)

        response = self.client.messages.create(
            model=config.model,
            max_tokens=config.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )

        raw_text = response.content[0].text
        parsed = self._parse_response(raw_text, config.format)

        samples = []
        for i, item in enumerate(parsed):
            samples.append(
                GeneratedSample(
                    id=start_id + i,
                    format=config.format,
                    difficulty=config.difficulty.value,
                    content=item,
                    topic=config.topic,
                    metadata={"model": config.model},
                )
            )
        return samples

    def _parse_response(self, raw: str, fmt: DatasetFormat) -> List[dict]:
        """
        Extract a JSON array from raw LLM output.
        Tolerates markdown fences and minor formatting issues.
        """
        raw = raw.strip()
        # Strip markdown code fences
        raw = re.sub(r"```[a-z]*\n?", "", raw).strip("`").strip()

        # Try direct parse first
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return self._validate_items(data, fmt)
            if isinstance(data, dict):
                # Might be wrapped: {"data": [...]}
                for v in data.values():
                    if isinstance(v, list):
                        return self._validate_items(v, fmt)
        except json.JSONDecodeError:
            pass

        # Try to extract [...] from the string
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                if isinstance(data, list):
                    return self._validate_items(data, fmt)
            except json.JSONDecodeError:
                pass

        raise ValueError(f"Could not parse JSON array from response:\n{raw[:300]}")

    def _validate_items(self, items: list, fmt: DatasetFormat) -> List[dict]:
        """Filter items to only those with the expected keys for the format."""
        required_keys = {
            DatasetFormat.QA: {"question", "answer"},
            DatasetFormat.INSTRUCTION: {"instruction", "response"},
            DatasetFormat.CONVERSATION: {"messages"},
            DatasetFormat.COMPLETION: {"prompt", "completion"},
        }
        keys = required_keys[fmt]
        valid = []
        for item in items:
            if isinstance(item, dict) and keys.issubset(item.keys()):
                valid.append(item)
        return valid

    def _deduplicate(self, samples: List[GeneratedSample]) -> List[GeneratedSample]:
        """
        Remove samples whose primary question/instruction/prompt is too similar
        to a previously seen one (Jaccard > 0.85 at token level).
        """
        from .scorer import _jaccard_similarity, _extract_text

        seen_texts: List[str] = []
        unique: List[GeneratedSample] = []

        for sample in samples:
            text = _extract_text(sample)
            is_dup = any(
                _jaccard_similarity(text, seen) > 0.85 for seen in seen_texts
            )
            if not is_dup:
                unique.append(sample)
                seen_texts.append(text)

        return unique

    def _score_all(
        self, samples: List[GeneratedSample], config: DatasetConfig, verbose: bool
    ) -> List[GeneratedSample]:
        """Score all samples: diversity (local) + coherence/accuracy (LLM)."""
        diversity_scores = compute_diversity_scores(samples)

        for i, sample in enumerate(samples):
            if verbose:
                print(f"    scoring {i + 1}/{len(samples)}...", end="\r", flush=True)
            sample.quality = score_sample(
                sample, config, self.client, diversity=diversity_scores[i]
            )
            time.sleep(0.3)  # avoid rate limiting on scoring calls

        if verbose:
            print(" " * 40, end="\r")  # clear the progress line

        return samples
