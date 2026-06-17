"""
Tests for promptwright.

Run with:
    python -m pytest tests/ -v
or:
    python tests/test_promptwright.py
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

# Make sure the package is importable from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from promptwright.exporter import export_jsonl, _stats_from_samples
from promptwright.models import (
    DatasetConfig,
    DatasetFormat,
    DifficultyLevel,
    GeneratedSample,
    QualityScore,
)
from promptwright.prompts import build_user_prompt, build_quality_prompt
from promptwright.scorer import (
    _jaccard_similarity,
    compute_diversity_scores,
    _extract_text,
)
from promptwright.generator import DatasetGenerator


# ─────────────────────────────────────────────
# Model tests
# ─────────────────────────────────────────────

class TestDatasetConfig(unittest.TestCase):

    def test_valid_config(self):
        cfg = DatasetConfig(topic="Python", format=DatasetFormat.QA, count=5)
        self.assertEqual(cfg.topic, "Python")
        self.assertEqual(cfg.format, DatasetFormat.QA)
        self.assertEqual(cfg.count, 5)

    def test_string_enum_coercion(self):
        cfg = DatasetConfig(topic="SQL", format="instruction", difficulty="hard")
        self.assertEqual(cfg.format, DatasetFormat.INSTRUCTION)
        self.assertEqual(cfg.difficulty, DifficultyLevel.HARD)

    def test_invalid_count_raises(self):
        with self.assertRaises(ValueError):
            DatasetConfig(topic="X", count=0)
        with self.assertRaises(ValueError):
            DatasetConfig(topic="X", count=501)

    def test_empty_topic_raises(self):
        with self.assertRaises(ValueError):
            DatasetConfig(topic="   ")


class TestQualityScore(unittest.TestCase):

    def test_overall_weighted(self):
        qs = QualityScore(coherence=1.0, accuracy=1.0, diversity=1.0, difficulty_match=1.0)
        self.assertAlmostEqual(qs.overall, 1.0)

    def test_overall_partial(self):
        qs = QualityScore(coherence=0.8, accuracy=0.6, diversity=0.5, difficulty_match=0.4)
        expected = 0.35 * 0.8 + 0.30 * 0.6 + 0.20 * 0.5 + 0.15 * 0.4
        self.assertAlmostEqual(qs.overall, round(expected, 4))

    def test_to_dict_keys(self):
        qs = QualityScore(coherence=0.9, accuracy=0.8, diversity=0.7, difficulty_match=0.6)
        d = qs.to_dict()
        self.assertIn("overall", d)
        self.assertIn("coherence", d)


class TestGeneratedSample(unittest.TestCase):

    def test_to_jsonl_dict_qa(self):
        sample = GeneratedSample(
            id=1,
            format=DatasetFormat.QA,
            difficulty="easy",
            content={"question": "What is 2+2?", "answer": "4"},
            topic="Math",
        )
        d = sample.to_jsonl_dict()
        self.assertEqual(d["question"], "What is 2+2?")
        self.assertEqual(d["format"], "qa")
        self.assertNotIn("quality", d)

    def test_to_jsonl_dict_with_quality(self):
        qs = QualityScore(coherence=0.9, accuracy=0.85, diversity=0.8, difficulty_match=0.7)
        sample = GeneratedSample(
            id=2,
            format=DatasetFormat.INSTRUCTION,
            difficulty="medium",
            content={"instruction": "Write a haiku", "response": "Old pond..."},
            quality=qs,
            topic="Poetry",
        )
        d = sample.to_jsonl_dict()
        self.assertIn("quality", d)
        self.assertIn("overall", d["quality"])


# ─────────────────────────────────────────────
# Prompt builder tests
# ─────────────────────────────────────────────

class TestPromptBuilder(unittest.TestCase):

    def test_qa_prompt_contains_topic(self):
        cfg = DatasetConfig(topic="Quantum computing", format=DatasetFormat.QA, count=5)
        prompt = build_user_prompt(cfg, 5)
        self.assertIn("Quantum computing", prompt)
        self.assertIn("5", prompt)

    def test_instruction_prompt_keys(self):
        cfg = DatasetConfig(topic="Sorting", format=DatasetFormat.INSTRUCTION, count=3)
        prompt = build_user_prompt(cfg, 3)
        self.assertIn("instruction", prompt.lower())
        self.assertIn("response", prompt.lower())

    def test_style_hint_injected(self):
        cfg = DatasetConfig(topic="Ethics", format=DatasetFormat.QA, count=2, style="Socratic")
        prompt = build_user_prompt(cfg, 2)
        self.assertIn("Socratic", prompt)

    def test_language_injected(self):
        cfg = DatasetConfig(topic="History", format=DatasetFormat.QA, count=2, language="Turkish")
        prompt = build_user_prompt(cfg, 2)
        self.assertIn("Turkish", prompt)

    def test_quality_prompt_contains_topic(self):
        cfg = DatasetConfig(topic="Biology", format=DatasetFormat.QA)
        sample_content = {"question": "What is DNA?", "answer": "Deoxyribonucleic acid."}
        prompt = build_quality_prompt(sample_content, cfg)
        self.assertIn("Biology", prompt)
        self.assertIn("coherence", prompt)


# ─────────────────────────────────────────────
# Scorer tests
# ─────────────────────────────────────────────

class TestScorer(unittest.TestCase):

    def test_jaccard_identical(self):
        self.assertAlmostEqual(_jaccard_similarity("hello world", "hello world"), 1.0)

    def test_jaccard_disjoint(self):
        self.assertAlmostEqual(_jaccard_similarity("foo bar", "baz qux"), 0.0)

    def test_jaccard_partial(self):
        score = _jaccard_similarity("hello world foo", "hello world bar")
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_diversity_single_sample(self):
        sample = GeneratedSample(
            id=1, format=DatasetFormat.QA, difficulty="easy",
            content={"question": "Q?", "answer": "A."}, topic="T"
        )
        scores = compute_diversity_scores([sample])
        self.assertEqual(scores, [1.0])

    def test_diversity_identical_samples(self):
        samples = [
            GeneratedSample(
                id=i, format=DatasetFormat.QA, difficulty="easy",
                content={"question": "Same question?", "answer": "Same answer."}, topic="T"
            )
            for i in range(3)
        ]
        scores = compute_diversity_scores(samples)
        for s in scores:
            self.assertAlmostEqual(s, 0.0)

    def test_diversity_different_samples(self):
        samples = [
            GeneratedSample(
                id=1, format=DatasetFormat.QA, difficulty="easy",
                content={"question": "What is Python?", "answer": "A programming language."}, topic="T"
            ),
            GeneratedSample(
                id=2, format=DatasetFormat.QA, difficulty="medium",
                content={"question": "Explain photosynthesis", "answer": "Plants convert sunlight."}, topic="T"
            ),
        ]
        scores = compute_diversity_scores(samples)
        for s in scores:
            self.assertGreater(s, 0.0)

    def test_extract_text_conversation(self):
        sample = GeneratedSample(
            id=1, format=DatasetFormat.CONVERSATION, difficulty="easy",
            content={"messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
            ]}, topic="T"
        )
        text = _extract_text(sample)
        self.assertIn("Hello", text)
        self.assertIn("Hi there", text)


# ─────────────────────────────────────────────
# Exporter tests
# ─────────────────────────────────────────────

class TestExporter(unittest.TestCase):

    def _make_samples(self, n=3):
        return [
            GeneratedSample(
                id=i,
                format=DatasetFormat.QA,
                difficulty="easy",
                content={"question": f"Question {i}?", "answer": f"Answer {i}."},
                quality=QualityScore(coherence=0.9, accuracy=0.85, diversity=0.8, difficulty_match=0.7),
                topic="Test",
            )
            for i in range(1, n + 1)
        ]

    def test_export_creates_jsonl(self):
        samples = self._make_samples()
        cfg = DatasetConfig(topic="Test", format=DatasetFormat.QA, count=3)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = export_jsonl(samples, cfg, output_dir=tmpdir)
            self.assertTrue(os.path.exists(path))
            with open(path) as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 3)
            for line in lines:
                obj = json.loads(line)
                self.assertIn("question", obj)
                self.assertIn("answer", obj)

    def test_export_creates_stats(self):
        samples = self._make_samples()
        cfg = DatasetConfig(topic="Test", format=DatasetFormat.QA, count=3)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = export_jsonl(samples, cfg, output_dir=tmpdir)
            stats_path = path.replace(".jsonl", "_stats.json")
            self.assertTrue(os.path.exists(stats_path))
            with open(stats_path) as f:
                stats = json.load(f)
            self.assertIn("quality", stats)
            self.assertIn("config", stats)

    def test_stats_from_empty(self):
        self.assertEqual(_stats_from_samples([]), {})

    def test_stats_mean_quality(self):
        samples = self._make_samples(4)
        stats = _stats_from_samples(samples)
        self.assertIn("quality", stats)
        self.assertIn("overall", stats["quality"])
        self.assertGreater(stats["quality"]["overall"]["mean"], 0)


# ─────────────────────────────────────────────
# Generator unit tests (mocked API)
# ─────────────────────────────────────────────

class TestGeneratorParsing(unittest.TestCase):
    """Tests for _parse_response and _deduplicate without hitting the API."""

    def setUp(self):
        # Create generator without a real API key by patching Anthropic client
        with patch("anthropic.Anthropic"):
            self.gen = DatasetGenerator(api_key="test-key")

    def test_parse_clean_json_array(self):
        raw = '[{"question": "What is 1+1?", "answer": "2"}]'
        result = self.gen._parse_response(raw, DatasetFormat.QA)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["question"], "What is 1+1?")

    def test_parse_json_with_markdown_fences(self):
        raw = '```json\n[{"question": "Q?", "answer": "A."}]\n```'
        result = self.gen._parse_response(raw, DatasetFormat.QA)
        self.assertEqual(len(result), 1)

    def test_parse_filters_invalid_keys(self):
        raw = '[{"question": "Q?", "answer": "A."}, {"wrong_key": "x"}]'
        result = self.gen._parse_response(raw, DatasetFormat.QA)
        self.assertEqual(len(result), 1)

    def test_parse_conversation_format(self):
        raw = '[{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}]'
        result = self.gen._parse_response(raw, DatasetFormat.CONVERSATION)
        self.assertEqual(len(result), 1)
        self.assertIn("messages", result[0])

    def test_deduplicate_removes_identical(self):
        samples = [
            GeneratedSample(
                id=i, format=DatasetFormat.QA, difficulty="easy",
                content={"question": "Same?", "answer": "Same."}, topic="T"
            )
            for i in range(3)
        ]
        unique = self.gen._deduplicate(samples)
        self.assertEqual(len(unique), 1)

    def test_deduplicate_keeps_different(self):
        samples = [
            GeneratedSample(
                id=1, format=DatasetFormat.QA, difficulty="easy",
                content={"question": "What is Python?", "answer": "A language."}, topic="T"
            ),
            GeneratedSample(
                id=2, format=DatasetFormat.QA, difficulty="medium",
                content={"question": "Explain neural networks", "answer": "Interconnected nodes."}, topic="T"
            ),
        ]
        unique = self.gen._deduplicate(samples)
        self.assertEqual(len(unique), 2)

    def test_config_for_batch_mixed(self):
        cfg = DatasetConfig(topic="X", difficulty=DifficultyLevel.MIXED)
        batch_cfg_0 = self.gen._config_for_batch(cfg, 0)
        batch_cfg_1 = self.gen._config_for_batch(cfg, 1)
        batch_cfg_2 = self.gen._config_for_batch(cfg, 2)
        self.assertEqual(batch_cfg_0.difficulty, DifficultyLevel.EASY)
        self.assertEqual(batch_cfg_1.difficulty, DifficultyLevel.MEDIUM)
        self.assertEqual(batch_cfg_2.difficulty, DifficultyLevel.HARD)

    def test_config_for_batch_non_mixed_unchanged(self):
        cfg = DatasetConfig(topic="X", difficulty=DifficultyLevel.HARD)
        batch_cfg = self.gen._config_for_batch(cfg, 0)
        self.assertEqual(batch_cfg.difficulty, DifficultyLevel.HARD)


# ─────────────────────────────────────────────
# CLI smoke test (no API call)
# ─────────────────────────────────────────────

class TestCLI(unittest.TestCase):

    def test_missing_topic_exits(self):
        """Calling CLI without --topic should exit with error."""
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "promptwright.cli"],
            capture_output=True, text=True,
            cwd=os.path.join(os.path.dirname(__file__), "..")
        )
        self.assertNotEqual(result.returncode, 0)

    def test_help_runs(self):
        """--help should exit 0."""
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "promptwright.cli", "--help"],
            capture_output=True, text=True,
            cwd=os.path.join(os.path.dirname(__file__), "..")
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("promptwright", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
