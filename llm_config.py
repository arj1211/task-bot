import json
import os
from dataclasses import dataclass
from typing import Any


@dataclass
class ModelConfig:
    id: str
    rank: int = 100


@dataclass
class ProviderConfig:
    name: str
    base_url: str
    api_key_env: str
    models: list[ModelConfig]


DEFAULT_PROVIDER_CONFIGS = [
    {
        "name": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "models": [
            {"id": "gemini-2.5-flash-lite", "rank": 10},
            {"id": "gemini-2.5-flash", "rank": 20},
            {"id": "gemini-3-flash-preview", "rank": 40},
            {"id": "gemma-3-4b-it", "rank": 50},
            {"id": "gemma-3-12b-it", "rank": 60},
            {"id": "gemma-3-27b-it", "rank": 70},
        ],
    },
    {
        "name": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "models": [
            {"id": "openrouter/aurora-alpha", "rank": 5},
            {"id": "stepfun/step-3.5-flash:free", "rank": 5},
            {"id": "arcee-ai/trinity-large-preview:free", "rank": 5},
            {"id": "arcee-ai/trinity-large-preview:free", "rank": 5},
            {"id": "liquid/lfm-2.5-1.2b-thinking:free", "rank": 5},
            {"id": "liquid/lfm-2.5-1.2b-instruct:free", "rank": 5},
            {"id": "nvidia/nemotron-3-nano-30b-a3b:free", "rank": 5},
            {"id": "arcee-ai/trinity-mini:free", "rank": 5},
            {"id": "openai/gpt-oss-120b:free", "rank": 30},
            {"id": "google/gemma-3-27b-it:free", "rank": 60},
        ],
    },
    {
        "name": "groq",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "models": [
            {"id": "openai/gpt-oss-120b", "rank": 15},
            {"id": "openai/gpt-oss-20b", "rank": 20},
            {"id": "llama-3.1-8b-instant", "rank": 25},
            {"id": "llama-3.3-70b-versatile", "rank": 50},
        ],
    },
]


def _parse_provider_dict(item: dict[str, Any]) -> ProviderConfig:
    models = [
        ModelConfig(id=model_item["id"], rank=int(model_item.get("rank", 100)))
        for model_item in item.get("models", [])
        if model_item.get("id")
    ]
    return ProviderConfig(
        name=item["name"],
        base_url=item["base_url"],
        api_key_env=item["api_key_env"],
        models=models,
    )


def _load_raw_provider_config() -> list[dict[str, Any]]:
    raw_json = os.getenv("LLM_PROVIDER_CONFIG_JSON")
    if not raw_json:
        return DEFAULT_PROVIDER_CONFIGS

    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return DEFAULT_PROVIDER_CONFIGS

    if not isinstance(parsed, list):
        return DEFAULT_PROVIDER_CONFIGS

    valid = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        if (
            not item.get("name")
            or not item.get("base_url")
            or not item.get("api_key_env")
        ):
            continue
        if not isinstance(item.get("models"), list):
            continue
        valid.append(item)

    return valid or DEFAULT_PROVIDER_CONFIGS


def get_provider_configs() -> list[ProviderConfig]:
    return [_parse_provider_dict(item) for item in _load_raw_provider_config()]


def get_provider_priority(provider_names: list[str]) -> list[str]:
    configured = os.getenv("LLM_PROVIDER_PRIORITY", "").strip()
    if not configured:
        return provider_names

    desired = [part.strip().lower() for part in configured.split(",") if part.strip()]
    final = []
    seen = set()

    for name in desired:
        if name in provider_names and name not in seen:
            final.append(name)
            seen.add(name)

    for name in provider_names:
        if name not in seen:
            final.append(name)

    return final
