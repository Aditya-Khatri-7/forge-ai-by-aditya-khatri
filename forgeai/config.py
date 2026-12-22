from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_env_file(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ without overriding existing vars."""
    path = env_path or Path(__file__).resolve().parents[1] / ".env"
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


load_env_file()

APP_NAME = "ForgeAI"
APP_TAGLINE = "The agent that builds agents"
DISTRIBUTION_RATIOS = {"answerable": 0.75, "out_of_scope": 0.20, "edge": 0.05}
EVAL_CATEGORIES = ("answerable", "out_of_scope", "edge")


def distribution_quotas(target_count: int) -> dict[str, int]:
    answerable = round(target_count * DISTRIBUTION_RATIOS["answerable"])
    out_of_scope = round(target_count * DISTRIBUTION_RATIOS["out_of_scope"])
    return {
        "answerable": answerable,
        "out_of_scope": out_of_scope,
        "edge": max(0, target_count - answerable - out_of_scope),
    }


DEFAULT_GEMINI_MODEL = os.getenv("FORGE_GEMINI_MODEL", "gemini-3.8-flash")
DEFAULT_GROQ_MODEL = os.getenv("FORGE_GROQ_MODEL", "llama-3.3-70b-versatile")
DEFAULT_TARGET_SCORE = 0.90
DEFAULT_MAX_ITERATIONS = 3
DEFAULT_MAX_TOKENS = 240_000
DEFAULT_MAX_LATENCY_SECONDS = 900
DEFAULT_TOP_K = 5
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 140
DEFAULT_EVAL_COUNT = 20


@dataclass(frozen=True)
class FactoryConfig:
    target_score: float = DEFAULT_TARGET_SCORE
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_latency_seconds: int = DEFAULT_MAX_LATENCY_SECONDS
    eval_count: int = DEFAULT_EVAL_COUNT
    gemini_model: str = DEFAULT_GEMINI_MODEL
    groq_model: str = DEFAULT_GROQ_MODEL
    human_checkpoint: bool = True
    allow_narrowed_scope: bool = True

    @classmethod
    def from_env(cls) -> "FactoryConfig":
        return cls(
            target_score=float(os.getenv("FORGE_TARGET_SCORE", DEFAULT_TARGET_SCORE)),
            max_iterations=int(os.getenv("FORGE_MAX_ITERATIONS", DEFAULT_MAX_ITERATIONS)),
            max_tokens=int(os.getenv("FORGE_MAX_TOKENS", DEFAULT_MAX_TOKENS)),
            max_latency_seconds=int(
                os.getenv("FORGE_MAX_LATENCY_SECONDS", DEFAULT_MAX_LATENCY_SECONDS)
            ),
            eval_count=int(os.getenv("FORGE_EVAL_COUNT", DEFAULT_EVAL_COUNT)),
            gemini_model=os.getenv("FORGE_GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            groq_model=os.getenv("FORGE_GROQ_MODEL", DEFAULT_GROQ_MODEL),
        )
