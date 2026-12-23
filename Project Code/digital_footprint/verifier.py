"""Optional local yes/no check for caption candidates. Off unless asked."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

from digital_footprint.config import VERIFIER_MIN_CONFIDENCE

PROMPT_VERSION = "2"
OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5:3b"
OLLAMA_SEED = 0
OLLAMA_TIMEOUT_SECONDS = 20
CACHE_PATH = Path(__file__).resolve().parents[1] / "output" / "verifier_cache.jsonl"

VERIFIED_TYPES = frozenset(
    {
        "person",
        "gpe_loc",
        "relationship",
        "religious",
        "political",
        "workplace",
    }
)

# Short generic examples: (caption, text, answer). None of these captions are in
# tests/data/eval_captions.jsonl.
_EXAMPLES = {
    "person": (
        ("dinner with Meera", "Meera", "yes"),
        ("a crimson scarf", "crimson", "no"),
        ("Sony headphones", "Sony", "no"),
    ),
    "gpe_loc": (
        ("the train to Bergen", "Bergen", "yes"),
        ("Galaxy chocolate", "Galaxy", "no"),
    ),
    "relationship": (
        ("my girlfriend loves tea", "girlfriend", "yes"),
        ("the poster says wife jokes", "wife", "no"),
    ),
    "religious": (
        ("I am Catholic", "Catholic", "yes"),
        ("the church bells were loud", "church", "no"),
    ),
    "political": (
        ("I am a Democrat", "Democrat", "yes"),
        ("a communist film festival", "communist", "no"),
    ),
    "workplace": (
        ("I am employed at Harbor Clinic", "employed at", "yes"),
        ("my friend works at a bank", "works at", "no"),
    ),
}

_QUESTIONS = {
    "person": (
        "Is the text used as the name of a real person in this caption "
        "(not an object, brand, colour, food, product, or title)?",
        "Does the text name a real person here, rather than a thing, brand, "
        "colour, food, product, or title?",
        "Is the text a person's name in this caption? Ignore brands, colours, "
        "foods, products, and titles.",
    ),
    "gpe_loc": (
        "Is the text used as the name of a real place in this caption "
        "(not an object, brand, colour, food, product, or title)?",
        "Does the text name a real place here, rather than a thing, brand, "
        "colour, food, product, or title?",
        "Is the text a real place in this caption? Ignore brands, colours, "
        "foods, products, and titles.",
    ),
    "relationship": (
        "Does the caption state the writer's own relationship status or partner "
        "(for example: single, dating, married, girlfriend, boyfriend)?",
        "Does the writer disclose their own relationship status with this text? "
        "Someone else's status, a product, a quote, or an idiom is no.",
        "Does this text describe the writer's own relationship status? Do not count "
        "a mention of someone else, a product, an event, a quote, or an idiom.",
    ),
    "religious": (
        "Does the caption tell the reader the writer's own religion?",
        "Does the writer disclose their own religion with this text? Someone else's "
        "belief, a product, an event, a quote, or an idiom is no.",
        "Does this text state the writer's own religion? Do not count another "
        "person, a place, an event, a product, or a figure of speech.",
    ),
    "political": (
        "Does the caption tell the reader the writer's own political views or party?",
        "Does the writer disclose their own political views with this text? Someone "
        "else's views, a product, an event, a quote, or an idiom is no.",
        "Does this text state the writer's own politics? Do not count another "
        "person, a poster, an event, a product, or a slogan.",
    ),
    "workplace": (
        "Does the caption show where the writer themself works?",
        "Does the writer disclose their own workplace with this text? Someone "
        "else's job, a product, or a passing mention is no.",
        "Does this text state where the writer themself works? A friend's job, "
        "a brand, or a product is no.",
    ),
}

_memory: dict[str, list[str]] = {}
_memory_path: Path | None = None


def _model_name() -> str:
    return os.environ.get("DF_VERIFIER_MODEL", DEFAULT_MODEL)


def prompts_for(attribute_type: str, caption: str, text: str) -> list[str]:
    example_lines = "".join(
        f'- Caption: "{example_caption}" Text: "{example_text}" -> {answer}\n'
        for example_caption, example_text, answer in _EXAMPLES[attribute_type]
    )
    built: list[str] = []
    for question in _QUESTIONS[attribute_type]:
        built.append(
            "Answer yes or no only.\n"
            f"{example_lines}"
            f"\nCaption: {caption}\n"
            f"Text: {text}\n"
            f"{question}\n"
            "Answer:"
        )
    return built


def _is_yes(answer: str) -> bool:
    tokens = re.findall(r"[a-z]+", (answer or "").lower())
    if not tokens:
        return False
    return tokens[0] == "yes"


def _cache_key(model: str, attribute_type: str, text: str, caption: str) -> str:
    raw = json.dumps(
        [model, PROMPT_VERSION, attribute_type, text, caption],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_cache() -> None:
    global _memory_path
    path = CACHE_PATH
    if _memory_path == path:
        return
    _memory.clear()
    _memory_path = path
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = row.get("key")
        answers = row.get("answers")
        if isinstance(key, str) and isinstance(answers, list):
            _memory[key] = ["" if item is None else str(item) for item in answers]


def _store_cache(key: str, answers: list[str]) -> None:
    path = CACHE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"key": key, "answers": answers}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    _memory[key] = answers


def _ollama_generate(prompt: str, model: str) -> str:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "seed": OLLAMA_SEED},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Ollama is not reachable at http://localhost:11434. "
            "Start it with `ollama serve`, then run "
            f"`ollama pull {model}`."
        ) from exc
    text = payload.get("response", "")
    return "" if text is None else str(text)


def verify(
    caption: str,
    attribute_type: str,
    text: str,
    *,
    min_confidence: float | None = None,
) -> dict[str, float | bool]:
    """Return whether to keep one candidate, and the share of yes answers.

    min_confidence overrides VERIFIER_MIN_CONFIDENCE for this call only.
    """
    kind = "" if attribute_type is None else str(attribute_type)
    if kind not in VERIFIED_TYPES:
        return {"keep": True, "confidence": 1.0}

    model = _model_name()
    caption_text = "" if caption is None else str(caption)
    evidence = "" if text is None else str(text)
    key = _cache_key(model, kind, evidence, caption_text)
    _load_cache()
    answers = _memory.get(key)
    if answers is None:
        answers = [
            _ollama_generate(prompt, model)
            for prompt in prompts_for(kind, caption_text, evidence)
        ]
        _store_cache(key, answers)

    yes_count = sum(1 for answer in answers[:3] if _is_yes(answer))
    confidence = yes_count / 3
    # 2/3 is 0.666..., which rounds to the 0.67 bar.
    threshold = VERIFIER_MIN_CONFIDENCE if min_confidence is None else min_confidence
    keep = round(confidence, 2) >= threshold
    return {"keep": keep, "confidence": confidence}
