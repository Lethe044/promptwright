# promptwright 🛠️

**LLM-powered synthetic dataset generator for fine-tuning and benchmarking.**

Generate high-quality, deduplicated, quality-scored datasets from a single topic and config — ready for HuggingFace, OpenAI fine-tuning, or any ML pipeline that reads JSONL.

```
pip install anthropic
python -m promptwright.cli --topic "Python decorators" --format qa --count 20
```

---

## Why promptwright?

Fine-tuning and benchmarking LLMs requires data. Real data is scarce, expensive to label, and hard to diversify. promptwright solves this:

- **Any topic → structured dataset** in seconds
- **4 formats**: Q&A, Instruction-Response, Conversation, Completion
- **3 difficulty levels** (or mixed): easy, medium, hard
- **Built-in quality scoring**: coherence, accuracy, diversity, difficulty match
- **Automatic deduplication**: removes near-identical samples before they waste compute
- **JSONL output**: one line per sample, directly compatible with HuggingFace Datasets and OpenAI fine-tuning APIs
- **Companion stats file**: aggregate quality metrics for every generation run

---

## Quick Start

```bash
git clone https://github.com/Lethe044/promptwright
cd promptwright
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...

# Generate 10 Q&A pairs about Python decorators
python -m promptwright.cli --topic "Python decorators" --format qa --count 10

# Generate 20 hard instruction-response pairs about SQL
python -m promptwright.cli --topic "SQL JOIN operations" --format instruction --count 20 --difficulty hard

# Generate a Turkish conversation dataset
python -m promptwright.cli --topic "customer support" --format conversation --count 5 --language Turkish

# Generate completion pairs with a Socratic style
python -m promptwright.cli --topic "ethics in AI" --format completion --count 8 --style "Socratic"
```

Output lands in `./output/` as a `.jsonl` file with a companion `_stats.json`.

---

## Output Formats

### `qa` — Question / Answer
```json
{"id": 1, "topic": "Python decorators", "format": "qa", "difficulty": "medium",
 "question": "What does functools.wraps do inside a decorator?",
 "answer": "It copies the wrapped function's metadata (name, docstring, etc.) to the wrapper, preventing the decorator from masking the original function's identity.",
 "quality": {"coherence": 0.95, "accuracy": 0.9, "diversity": 0.82, "difficulty_match": 0.88, "overall": 0.908}}
```

### `instruction` — Instruction / Response
```json
{"id": 1, "format": "instruction",
 "instruction": "Write a Python decorator that measures execution time of any function.",
 "response": "import time\nfrom functools import wraps\n\ndef timer(func):\n    @wraps(func)\n    def wrapper(*args, **kwargs):\n        start = time.perf_counter()\n        result = func(*args, **kwargs)\n        elapsed = time.perf_counter() - start\n        print(f'{func.__name__} ran in {elapsed:.4f}s')\n        return result\n    return wrapper"}
```

### `conversation` — Multi-turn Chat
```json
{"id": 1, "format": "conversation",
 "messages": [
   {"role": "user", "content": "Can you explain what a decorator is in Python?"},
   {"role": "assistant", "content": "A decorator is a function that wraps another function..."},
   {"role": "user", "content": "Can you show me a simple example?"},
   {"role": "assistant", "content": "Sure! Here's a basic logging decorator..."}
 ]}
```

### `completion` — Prompt / Completion
```json
{"id": 1, "format": "completion",
 "prompt": "Python decorators are a powerful feature that allow you to",
 "completion": "modify or extend the behavior of functions or classes without changing their source code directly. They work by wrapping a function in another function..."}
```

---

## Python API

```python
from promptwright import DatasetGenerator, DatasetConfig, DatasetFormat, DifficultyLevel

gen = DatasetGenerator()  # reads ANTHROPIC_API_KEY from env

config = DatasetConfig(
    topic="reinforcement learning from human feedback",
    format=DatasetFormat.INSTRUCTION,
    count=50,
    difficulty=DifficultyLevel.HARD,
    language="English",
    style="academic",
)

samples = gen.generate(config, score=True, deduplicate=True)
path = gen.export(samples, config, output_dir="datasets/rlhf")

print(f"Saved {len(samples)} samples to {path}")
```

---

## Quality Scoring

Every sample is scored on four dimensions:

| Dimension | Weight | What it measures |
|---|---|---|
| `coherence` | 35% | Answer/response is directly relevant and logically sound |
| `accuracy` | 30% | Content appears factually correct |
| `diversity` | 20% | How different this sample is from others in the batch |
| `difficulty_match` | 15% | Matches the requested difficulty level |

The `overall` score is a weighted average. All scores are 0.0–1.0.

Diversity is computed locally via token-level Jaccard distance — no extra API call.
Coherence, accuracy, and difficulty_match are scored by Claude in a separate evaluation call.

---

## Stats File

Every export produces a `_stats.json` alongside the `.jsonl`:

```json
{
  "total_samples": 20,
  "scored_samples": 20,
  "quality": {
    "overall": {"mean": 0.872, "min": 0.741, "max": 0.951, "stdev": 0.054},
    "coherence_mean": 0.901,
    "diversity_mean": 0.834
  },
  "difficulty_distribution": {"easy": 7, "medium": 7, "hard": 6},
  "config": {"topic": "Python decorators", "format": "qa", "count": 20, ...},
  "generated_at": "2026-06-18T14:32:01.123456"
}
```

---

## CLI Reference

```
python -m promptwright.cli [OPTIONS]

Required:
  --topic TEXT          Subject matter for the dataset

Options:
  --format              qa | instruction | conversation | completion  (default: qa)
  --count INT           Number of samples to generate  (default: 10)
  --difficulty          easy | medium | hard | mixed  (default: mixed)
  --language TEXT       Output language  (default: English)
  --style TEXT          Optional style hint (e.g. "Socratic", "concise")
  --output-dir TEXT     Output directory  (default: ./output)
  --no-score            Skip quality scoring
  --no-dedup            Skip deduplication
  --model TEXT          Claude model string  (default: claude-sonnet-4-6)
  --api-key TEXT        Anthropic API key (or set ANTHROPIC_API_KEY)
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

All tests run without an API key — the generator is mocked where network calls would otherwise occur.

---

## Project Structure

```
promptwright/
├── promptwright/
│   ├── __init__.py       # Public API
│   ├── __main__.py       # python -m promptwright entry
│   ├── cli.py            # CLI (argparse)
│   ├── generator.py      # DatasetGenerator — main orchestrator
│   ├── models.py         # DatasetConfig, GeneratedSample, QualityScore
│   ├── prompts.py        # Prompt templates per format/difficulty
│   ├── scorer.py         # Quality scoring (LLM + diversity)
│   └── exporter.py       # JSONL export + stats
├── tests/
│   └── test_promptwright.py
├── examples/
│   └── quickstart.py
├── output/               # Generated datasets land here
├── requirements.txt
├── setup.py
└── README.md
```

---

## License

MIT — see [LICENSE](LICENSE).
