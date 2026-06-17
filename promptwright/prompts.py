"""
Prompt templates and builder for promptwright.
Each format gets a dedicated system prompt and a parameterized user prompt.
"""

from .models import DatasetConfig, DatasetFormat, DifficultyLevel

# ─────────────────────────────────────────────
# Difficulty descriptors injected into prompts
# ─────────────────────────────────────────────
DIFFICULTY_GUIDE = {
    DifficultyLevel.EASY: (
        "beginner-friendly, clear and straightforward, "
        "requires only basic familiarity with the topic"
    ),
    DifficultyLevel.MEDIUM: (
        "intermediate level, assumes some background knowledge, "
        "requires reasoning or application of concepts"
    ),
    DifficultyLevel.HARD: (
        "advanced, expert-level, requires deep understanding, "
        "may involve edge cases, nuance, or synthesis across concepts"
    ),
    DifficultyLevel.MIXED: (
        "varied difficulty — some easy, some medium, some hard; "
        "distribute difficulty naturally across samples"
    ),
}

# ─────────────────────────────────────────────
# System prompts per format
# ─────────────────────────────────────────────
SYSTEM_PROMPTS = {
    DatasetFormat.QA: """You are a dataset generation engine. Your job is to produce \
high-quality question-answer pairs for machine learning datasets.

Rules:
- Every question must be self-contained and unambiguous.
- Answers must be correct, concise, and complete.
- Do NOT number the items or add preamble text.
- Output ONLY valid JSON — an array of objects with keys "question" and "answer".
- No markdown fences. No explanation. Just the JSON array.""",

    DatasetFormat.INSTRUCTION: """You are a dataset generation engine. Your job is to produce \
high-quality instruction-response pairs for instruction-tuning datasets.

Rules:
- Instructions must be clear, actionable tasks a language model should execute.
- Responses must directly and completely fulfill the instruction.
- Output ONLY valid JSON — an array of objects with keys "instruction" and "response".
- No markdown fences. No explanation. Just the JSON array.""",

    DatasetFormat.CONVERSATION: """You are a dataset generation engine. Your job is to produce \
realistic multi-turn conversations for conversational AI training.

Rules:
- Each conversation should have 3–6 turns (alternating user/assistant).
- Conversations should feel natural and progress logically.
- Output ONLY valid JSON — an array of objects, each with a "messages" key containing \
an array of {"role": "user"|"assistant", "content": "..."} objects.
- No markdown fences. No explanation. Just the JSON array.""",

    DatasetFormat.COMPLETION: """You are a dataset generation engine. Your job is to produce \
prompt-completion pairs for language model pre-training or fine-tuning.

Rules:
- Prompts should be partial texts that a model would naturally continue.
- Completions should be the ideal continuation (1–3 paragraphs).
- Output ONLY valid JSON — an array of objects with keys "prompt" and "completion".
- No markdown fences. No explanation. Just the JSON array.""",
}


def build_user_prompt(config: DatasetConfig, batch_size: int) -> str:
    """
    Build the user-facing prompt for a generation batch.

    Args:
        config:     Dataset configuration.
        batch_size: How many samples to request in this batch.

    Returns:
        Formatted user prompt string.
    """
    difficulty_desc = DIFFICULTY_GUIDE[config.difficulty]
    style_hint = f" Style: {config.style}." if config.style else ""

    format_specifics = {
        DatasetFormat.QA: (
            f"Generate exactly {batch_size} question-answer pairs about: {config.topic}.\n"
            f"Difficulty: {difficulty_desc}.{style_hint}\n"
            f"Language: {config.language}.\n"
            "Output a JSON array with objects: [{\"question\": \"...\", \"answer\": \"...\"}]"
        ),
        DatasetFormat.INSTRUCTION: (
            f"Generate exactly {batch_size} instruction-response pairs about: {config.topic}.\n"
            f"Difficulty: {difficulty_desc}.{style_hint}\n"
            f"Language: {config.language}.\n"
            "Output a JSON array with objects: [{\"instruction\": \"...\", \"response\": \"...\"}]"
        ),
        DatasetFormat.CONVERSATION: (
            f"Generate exactly {batch_size} multi-turn conversations about: {config.topic}.\n"
            f"Difficulty: {difficulty_desc}.{style_hint}\n"
            f"Language: {config.language}.\n"
            "Output a JSON array with objects: "
            "[{\"messages\": [{\"role\": \"user\", \"content\": \"...\"}, ...]}]"
        ),
        DatasetFormat.COMPLETION: (
            f"Generate exactly {batch_size} prompt-completion pairs about: {config.topic}.\n"
            f"Difficulty: {difficulty_desc}.{style_hint}\n"
            f"Language: {config.language}.\n"
            "Output a JSON array with objects: [{\"prompt\": \"...\", \"completion\": \"...\"}]"
        ),
    }

    return format_specifics[config.format]


def build_quality_prompt(sample_content: dict, config: DatasetConfig) -> str:
    """
    Build a self-evaluation prompt that scores a single sample.

    Returns:
        Prompt that asks the model to return a JSON quality object.
    """
    difficulty_desc = DIFFICULTY_GUIDE.get(
        DifficultyLevel(config.difficulty) if isinstance(config.difficulty, str)
        else config.difficulty,
        ""
    )
    return (
        f"Evaluate this dataset sample for the topic '{config.topic}'.\n\n"
        f"Sample:\n{sample_content}\n\n"
        f"Expected difficulty: {difficulty_desc}\n\n"
        "Score the sample on these dimensions (each 0.0 to 1.0):\n"
        "- coherence: Is the answer/response coherent and directly relevant?\n"
        "- accuracy: Does the content appear factually correct and sound?\n"
        "- difficulty_match: Does it match the expected difficulty level?\n\n"
        "Output ONLY a JSON object: "
        "{\"coherence\": 0.0, \"accuracy\": 0.0, \"difficulty_match\": 0.0}\n"
        "No explanation. No markdown. Just the JSON."
    )
