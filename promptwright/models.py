"""
Data models for promptwright.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class DatasetFormat(str, Enum):
    """Output format for generated datasets."""
    QA = "qa"                        # Question / Answer pairs
    INSTRUCTION = "instruction"      # Instruction / Response pairs
    CONVERSATION = "conversation"    # Multi-turn chat
    COMPLETION = "completion"        # Prompt / Completion pairs


class DifficultyLevel(str, Enum):
    """Difficulty level for generated samples."""
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    MIXED = "mixed"


@dataclass
class DatasetConfig:
    """
    Configuration for a dataset generation job.

    Attributes:
        topic:       Subject matter for the dataset (e.g. "Python decorators")
        format:      Output format — qa / instruction / conversation / completion
        count:       Number of samples to generate
        difficulty:  easy / medium / hard / mixed
        language:    Output language (default: "English")
        style:       Optional style hint (e.g. "Socratic", "concise", "academic")
        model:       Claude model string to use
        max_tokens:  Max tokens per API call
    """
    topic: str
    format: DatasetFormat = DatasetFormat.QA
    count: int = 10
    difficulty: DifficultyLevel = DifficultyLevel.MIXED
    language: str = "English"
    style: Optional[str] = None
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 2048

    def __post_init__(self):
        if self.count < 1 or self.count > 500:
            raise ValueError("count must be between 1 and 500")
        if not self.topic.strip():
            raise ValueError("topic cannot be empty")
        if isinstance(self.format, str):
            self.format = DatasetFormat(self.format)
        if isinstance(self.difficulty, str):
            self.difficulty = DifficultyLevel(self.difficulty)


@dataclass
class QualityScore:
    """Quality evaluation for a single generated sample."""
    coherence: float       # 0–1: Is the answer coherent with the question?
    accuracy: float        # 0–1: Does it look factually sound?
    diversity: float       # 0–1: How different from other samples (set externally)?
    difficulty_match: float  # 0–1: Does it match the requested difficulty?

    @property
    def overall(self) -> float:
        return round(
            0.35 * self.coherence
            + 0.30 * self.accuracy
            + 0.20 * self.diversity
            + 0.15 * self.difficulty_match,
            4,
        )

    def to_dict(self) -> dict:
        return {
            "coherence": self.coherence,
            "accuracy": self.accuracy,
            "diversity": self.diversity,
            "difficulty_match": self.difficulty_match,
            "overall": self.overall,
        }


@dataclass
class GeneratedSample:
    """A single generated dataset sample."""
    id: int
    format: DatasetFormat
    difficulty: str
    content: dict                  # format-specific fields
    quality: Optional[QualityScore] = None
    topic: str = ""
    metadata: dict = field(default_factory=dict)

    def to_jsonl_dict(self) -> dict:
        """Return a flat dict ready for JSONL export."""
        base = {
            "id": self.id,
            "topic": self.topic,
            "format": self.format.value,
            "difficulty": self.difficulty,
            **self.content,
        }
        if self.quality:
            base["quality"] = self.quality.to_dict()
        if self.metadata:
            base["metadata"] = self.metadata
        return base
