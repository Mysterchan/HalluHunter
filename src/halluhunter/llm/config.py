from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import os
from typing import Mapping

_DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com",
    "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}

_ENV_API_KEYS = {
    "openai": ["OPENAI_API_KEY", "OPENAI_KEY"],
    "anthropic": ["ANTHROPIC_API_KEY", "ANTHROPIC_KEY"],
    "deepseek": ["DEEPSEEK_API_KEY", "DEEPSEEK_KEY"],
    "dashscope": ["DASHSCOPE_API_KEY", "DASHSCOPE_KEY", "QWEN_API_KEY"],
    "gemini": ["GEMINI_API_KEY", "GEMINI_KEY"],
}

_ENV_BASE_URLS = {
    "openai": "OPENAI_BASE_URL",
    "deepseek": "DEEPSEEK_BASE_URL",
    "dashscope": "DASHSCOPE_BASE_URL",
    "gemini": "GEMINI_BASE_URL",
}

_KEY_ALIASES = {
    "openai": [
        "openai",
        "openai_api_key",
        "openai_key",
        "chatgpt",
        "chatanywhere",
        "api_keys",
        "apikeys",
    ],
    "anthropic": ["anthropic", "anthropic_api_key", "anthropic_key", "claude"],
    "deepseek": ["deepseek", "deepseek_api_key", "deepseek_key"],
    "dashscope": ["dashscope", "dashscope_api_key", "dashscope_key", "qwen", "aliyun"],
    "gemini": ["gemini", "gemini_api_key", "gemini_key"],
}


@dataclass(frozen=True)
class LLMSettings:
    openai_api_key: str | None
    anthropic_api_key: str | None
    deepseek_api_key: str | None
    dashscope_api_key: str | None
    gemini_api_key: str | None
    openai_base_url: str
    deepseek_base_url: str
    dashscope_base_url: str
    gemini_base_url: str


def _read_dotenv_file(path: Path) -> Mapping[str, str]:
    data: dict[str, str] = {}
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return data

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            data[key] = value
    return data


def _apply_dotenv(paths: list[Path]) -> None:
    for path in paths:
        if not path.is_file():
            continue
        for key, value in _read_dotenv_file(path).items():
            os.environ.setdefault(key, value)


def _select_root_paths() -> list[Path]:
    roots: list[Path] = [Path.cwd()]
    try:
        repo_root = Path(__file__).resolve().parents[3]
        roots.append(repo_root)
    except IndexError:
        pass

    seen = set()
    unique_roots: list[Path] = []
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        unique_roots.append(root)
    return unique_roots


def _load_apikey_json(paths: list[Path]) -> dict[str, str]:
    candidates: list[Path] = []
    override = os.environ.get("HalluHunter_APIKEY_PATH")
    if override:
        candidates.append(Path(override))

    for root in paths:
        candidates.append(root / "apikey.json")

    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        return _normalize_apikey_payload(data)

    return {}


def _normalize_apikey_payload(payload: object) -> dict[str, str]:
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, str) and item.strip():
                return {"openai": item.strip()}
        return {}

    if not isinstance(payload, dict):
        return {}

    normalized: dict[str, str] = {}
    lowered = {str(k).lower(): v for k, v in payload.items()}
    for provider, aliases in _KEY_ALIASES.items():
        for alias in aliases:
            value = lowered.get(alias.lower())
            if isinstance(value, list):
                value = next((v for v in value if isinstance(v, str) and v.strip()), None)
            if isinstance(value, str) and value.strip():
                normalized[provider] = value.strip()
                break
    return normalized


def _get_env_value(keys: list[str]) -> str | None:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return None


@lru_cache(maxsize=1)
def get_settings() -> LLMSettings:
    roots = _select_root_paths()
    _apply_dotenv([root / ".env" for root in roots])

    apikeys = _load_apikey_json(roots)

    openai_api_key = _get_env_value(_ENV_API_KEYS["openai"]) or apikeys.get("openai")
    anthropic_api_key = _get_env_value(_ENV_API_KEYS["anthropic"]) or apikeys.get("anthropic")
    deepseek_api_key = _get_env_value(_ENV_API_KEYS["deepseek"]) or apikeys.get("deepseek")
    dashscope_api_key = _get_env_value(_ENV_API_KEYS["dashscope"]) or apikeys.get("dashscope")
    gemini_api_key = _get_env_value(_ENV_API_KEYS["gemini"]) or apikeys.get("gemini")

    openai_base_url = os.environ.get(_ENV_BASE_URLS["openai"], _DEFAULT_BASE_URLS["openai"])
    deepseek_base_url = os.environ.get(_ENV_BASE_URLS["deepseek"], _DEFAULT_BASE_URLS["deepseek"])
    dashscope_base_url = os.environ.get(
        _ENV_BASE_URLS["dashscope"], _DEFAULT_BASE_URLS["dashscope"]
    )
    gemini_base_url = os.environ.get(_ENV_BASE_URLS["gemini"], _DEFAULT_BASE_URLS["gemini"])

    return LLMSettings(
        openai_api_key=openai_api_key,
        anthropic_api_key=anthropic_api_key,
        deepseek_api_key=deepseek_api_key,
        dashscope_api_key=dashscope_api_key,
        gemini_api_key=gemini_api_key,
        openai_base_url=openai_base_url,
        deepseek_base_url=deepseek_base_url,
        dashscope_base_url=dashscope_base_url,
        gemini_base_url=gemini_base_url,
    )


def resolve_api_key(provider: str, override_key: str | None = None) -> str:
    if override_key:
        return override_key

    settings = get_settings()
    value = {
        "openai": settings.openai_api_key,
        "anthropic": settings.anthropic_api_key,
        "deepseek": settings.deepseek_api_key,
        "dashscope": settings.dashscope_api_key,
        "gemini": settings.gemini_api_key,
    }.get(provider)

    if value:
        return value

    env_keys = ", ".join(_ENV_API_KEYS.get(provider, []))
    raise ValueError(
        "Missing API key for provider '%s'. Set %s or provide apikey.json." % (provider, env_keys)
    )


def resolve_base_url(provider: str, default_url: str) -> str:
    settings = get_settings()
    return {
        "openai": settings.openai_base_url,
        "deepseek": settings.deepseek_base_url,
        "dashscope": settings.dashscope_base_url,
        "gemini": settings.gemini_base_url,
    }.get(provider, default_url)
