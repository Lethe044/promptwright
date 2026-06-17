"""
promptwright CLI

Usage:
    python -m promptwright.cli --topic "Python decorators" --format qa --count 10
    python -m promptwright.cli --help
"""

import argparse
import os
import sys

from .generator import DatasetGenerator
from .models import DatasetConfig, DatasetFormat, DifficultyLevel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="promptwright",
        description="🛠️  promptwright — LLM-powered synthetic dataset generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m promptwright.cli --topic "Python decorators" --format qa --count 10
  python -m promptwright.cli --topic "SQL joins" --format instruction --count 20 --difficulty hard
  python -m promptwright.cli --topic "customer support" --format conversation --count 5 --language Turkish
  python -m promptwright.cli --topic "creative writing" --format completion --count 8 --style "concise"
        """,
    )

    parser.add_argument("--topic", required=True, help="Subject matter for the dataset")
    parser.add_argument(
        "--format",
        choices=[f.value for f in DatasetFormat],
        default="qa",
        help="Output format: qa | instruction | conversation | completion (default: qa)",
    )
    parser.add_argument(
        "--count", type=int, default=10, help="Number of samples to generate (default: 10)"
    )
    parser.add_argument(
        "--difficulty",
        choices=[d.value for d in DifficultyLevel],
        default="mixed",
        help="Difficulty level (default: mixed)",
    )
    parser.add_argument("--language", default="English", help="Output language (default: English)")
    parser.add_argument("--style", default=None, help="Optional style hint (e.g. 'Socratic')")
    parser.add_argument(
        "--output-dir", default="output", help="Output directory (default: ./output)"
    )
    parser.add_argument("--no-score", action="store_true", help="Skip quality scoring")
    parser.add_argument("--no-dedup", action="store_true", help="Skip deduplication")
    parser.add_argument(
        "--model", default="claude-sonnet-4-6", help="Claude model string"
    )
    parser.add_argument(
        "--api-key", default=None, help="Anthropic API key (or set ANTHROPIC_API_KEY)"
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Resolve API key
    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print(
            "ERROR: No API key found. Set ANTHROPIC_API_KEY or pass --api-key.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        config = DatasetConfig(
            topic=args.topic,
            format=DatasetFormat(args.format),
            count=args.count,
            difficulty=DifficultyLevel(args.difficulty),
            language=args.language,
            style=args.style,
            model=args.model,
        )
    except ValueError as e:
        print(f"ERROR: Invalid config — {e}", file=sys.stderr)
        sys.exit(1)

    generator = DatasetGenerator(api_key=api_key)

    samples = generator.generate(
        config,
        score=not args.no_score,
        deduplicate=not args.no_dedup,
        verbose=True,
    )

    path = generator.export(samples, config, output_dir=args.output_dir)

    print(f"\n  📁 Saved to: {path}")
    stats_path = path.replace(".jsonl", "_stats.json")
    if os.path.exists(stats_path):
        print(f"  📊 Stats   : {stats_path}")
    print()


if __name__ == "__main__":
    main()
