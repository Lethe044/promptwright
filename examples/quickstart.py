"""
promptwright — quick start example.

Run:
    python examples/quickstart.py

Requires ANTHROPIC_API_KEY to be set.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from promptwright import DatasetGenerator, DatasetConfig, DatasetFormat, DifficultyLevel


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Set ANTHROPIC_API_KEY first.")
        sys.exit(1)

    # ── Example 1: QA dataset ──────────────────────────────────
    print("=" * 55)
    print("Example 1 — Q&A dataset: Python decorators")
    print("=" * 55)

    gen = DatasetGenerator(api_key=api_key)

    config = DatasetConfig(
        topic="Python decorators",
        format=DatasetFormat.QA,
        count=6,
        difficulty=DifficultyLevel.MIXED,
        language="English",
    )

    samples = gen.generate(config)
    path = gen.export(samples, config, output_dir="output/examples")
    print(f"\nSaved: {path}\n")

    # Print a preview
    print("Preview (first 2 samples):")
    for s in samples[:2]:
        print(f"  Q: {s.content.get('question', '')[:80]}")
        print(f"  A: {s.content.get('answer', '')[:80]}")
        if s.quality:
            print(f"  Quality: {s.quality.overall:.3f}")
        print()

    # ── Example 2: Instruction dataset ────────────────────────
    print("=" * 55)
    print("Example 2 — Instruction dataset: SQL")
    print("=" * 55)

    config2 = DatasetConfig(
        topic="SQL JOIN operations",
        format=DatasetFormat.INSTRUCTION,
        count=4,
        difficulty=DifficultyLevel.MEDIUM,
    )

    samples2 = gen.generate(config2)
    path2 = gen.export(samples2, config2, output_dir="output/examples")
    print(f"\nSaved: {path2}\n")

    print("Preview (first sample):")
    s = samples2[0]
    print(f"  Instruction: {s.content.get('instruction', '')[:100]}")
    print(f"  Response:    {s.content.get('response', '')[:100]}")
    print()


if __name__ == "__main__":
    main()
