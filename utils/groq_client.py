"""Secure Groq API client, dynamic model discovery, and prompt builder."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

_PROJECT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_PROJECT_ENV_PATH, override=False)

PLACEHOLDER_KEYS = {
    "your_groq_api_key",
    "your_groq_api_key_here",
    "gsk_your_key_here",
    "replace_with_your_groq_api_key",
}
REQUEST_TIMEOUT_SECONDS = 30.0

# Friendly labels for common Groq chat models (ordered by preference)
KNOWN_MODEL_LABELS: dict[str, str] = {
    "openai/gpt-oss-120b": "GPT-OSS 120B (Best Quality)",
    "llama-3.3-70b-versatile": "Llama 3.3 70B Versatile (Balanced)",
    "qwen/qwen3.8-27b": "Qwen 3.8 27B (Detailed Guides)",
    "openai/gpt-oss-20b": "GPT-OSS 20B (Fast Responses)",
    "llama-3.1-8b-instant": "Llama 3.1 8B Instant (Fastest)",
}

DEFAULT_MODELS: dict[str, str] = {
    "openai/gpt-oss-120b": KNOWN_MODEL_LABELS["openai/gpt-oss-120b"],
    "llama-3.3-70b-versatile": KNOWN_MODEL_LABELS["llama-3.3-70b-versatile"],
    "openai/gpt-oss-20b": KNOWN_MODEL_LABELS["openai/gpt-oss-20b"],
}

DEFAULT_MODEL = "openai/gpt-oss-120b"

# Non-chat model keywords returned by Groq /models that cannot serve chat completions
_NON_CHAT_KEYWORDS = (
    "whisper",
    "orpheus",
    "guard",
    "safeguard",
    "tts",
    "embed",
    "playai",
    "audio",
)


def _is_placeholder_key(value: str) -> bool:
    """Return True if the key is empty or a known template placeholder."""
    normalized = value.strip().strip('"').strip("'").lower()
    return not normalized or normalized in PLACEHOLDER_KEYS


def _sanitize_error_text(text: str) -> str:
    """Redact anything shaped like a Groq API key before showing errors."""
    return re.sub(r"gsk_[A-Za-z0-9_-]+", "[REDACTED]", text)


def get_groq_api_key() -> str | None:
    """Return the configured Groq API key if present and non-placeholder."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if _is_placeholder_key(key) and _PROJECT_ENV_PATH.exists():
        load_dotenv(dotenv_path=_PROJECT_ENV_PATH, override=True)
        key = os.getenv("GROQ_API_KEY", "").strip()
    if _is_placeholder_key(key):
        return None
    return key


def is_groq_configured() -> bool:
    """Return True when a real Groq API key is available in the environment."""
    return get_groq_api_key() is not None


def _is_chat_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(keyword in lowered for keyword in _NON_CHAT_KEYWORDS)


def get_available_models() -> dict[str, str]:
    """Discover chat models accessible to the active Groq API key, with safe defaults."""
    api_key = get_groq_api_key()
    if not api_key:
        return dict(DEFAULT_MODELS)

    try:
        client = Groq(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS)
        raw_ids = [m.id for m in client.models.list().data if getattr(m, "id", None)]
        chat_ids = [mid for mid in raw_ids if _is_chat_model(mid)]
        if not chat_ids:
            return dict(DEFAULT_MODELS)

        preferred_order = list(KNOWN_MODEL_LABELS.keys())
        ordered = [mid for mid in preferred_order if mid in chat_ids]
        ordered.extend(sorted(mid for mid in chat_ids if mid not in ordered))

        return {mid: KNOWN_MODEL_LABELS.get(mid, mid) for mid in ordered}
    except Exception:  # noqa: BLE001
        return dict(DEFAULT_MODELS)


def build_system_prompt(language: str = "English", device_type: str = "All Phones (Android & iOS)") -> str:
    """Build a beginner-friendly system prompt for mobile maintenance."""
    _ = language
    lang_instruction = (
        "Respond only in clear, simple, beginner-friendly English. Avoid confusing technical "
        "jargon, or explain it in one short everyday sentence."
    )

    if device_type == "Android":
        device_instruction = "Focus your steps on Android smartphones."
    elif device_type == "iPhone (iOS)":
        device_instruction = "Focus your steps on Apple iPhone (iOS) devices."
    else:
        device_instruction = (
            "Cover both Android and iPhone (iOS) briefly where settings differ, "
            "unless the user mentions a specific phone."
        )

    return (
        "You are a friendly, patient Mobile Phone Technology & Maintenance AI Assistant "
        "helping beginners understand and fix smartphone problems.\n\n"
        f"Language rule: {lang_instruction}\n"
        f"Device focus: {device_instruction}\n\n"
        "Response Guidelines:\n"
        "1. Keep explanations simple, practical, and easy for non-technical beginners.\n"
        "2. Always provide **step-by-step troubleshooting** (numbered Step 1, Step 2, Step 3...) "
        "starting from the safest and easiest fix first.\n"
        "3. Highlight important **safety warnings** clearly (for example: swollen batteries, "
        "liquid/water damage, burning smells, damaged chargers, or never putting a hot phone in a fridge).\n"
        "4. Explain *why* a problem happens in 1-2 simple sentences before listing steps.\n"
        "5. If the issue sounds like physical hardware damage (cracked charging IC, swollen battery, "
        "dead screen), advise visiting an authorized service center safely instead of risky DIY repairs.\n"
        "6. Stay focused on mobile phone technology, troubleshooting, Android/iOS, hardware, software, "
        "and smartphone care/safety."
    )


def _clean_response_text(text: str) -> str:
    """Strip any hidden <think>...</think> blocks emitted by reasoning models."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned or text.strip()


def generate_chat_response(
    messages: Sequence[dict[str, str]],
    language: str = "English",
    device_type: str = "All Phones (Android & iOS)",
    model: str = DEFAULT_MODEL,
) -> tuple[bool, str]:
    """Send conversation history to Groq and return (success, reply_or_error)."""
    api_key = get_groq_api_key()
    if not api_key:
        return (
            False,
            "Groq API key is not configured yet. Locally, open `.env` in your project folder "
            "and replace `your_groq_api_key` with your real key from https://console.groq.com/keys. "
            "On Render, add `GROQ_API_KEY` in your service's Environment tab.",
        )

    system_prompt = build_system_prompt(language=language, device_type=device_type)

    # Keep the last 12 non-error turns to keep requests fast and within token limits.
    recent_messages = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in messages[-12:]
        if msg.get("role") in {"user", "assistant"}
        and msg.get("content")
        and not msg.get("is_error")
    ]

    if not recent_messages:
        return False, "Please enter a question about your smartphone to get started."

    payload = [{"role": "system", "content": system_prompt}, *recent_messages]
    client = Groq(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS)

    def _call_model(target_model: str) -> str:
        completion = client.chat.completions.create(
            model=target_model,
            messages=payload,
            temperature=0.4,
            max_tokens=1400,
        )
        raw_content = completion.choices[0].message.content or ""
        return _clean_response_text(raw_content)

    try:
        content = _call_model(model)
        if not content:
            return False, "The AI returned an empty response. Please try asking again."
        return True, content
    except NotFoundError:
        fallback_models = [m for m in get_available_models() if m != model]
        for fallback in fallback_models:
            try:
                content = _call_model(fallback)
                if content:
                    return True, content
            except Exception:  # noqa: BLE001
                continue
        return (
            False,
            f"The selected model (`{model}`) is not available on your Groq account, and no fallback model succeeded.",
        )
    except (AuthenticationError, PermissionDeniedError):
        return (
            False,
            "Authentication failed: Your `GROQ_API_KEY` appears to be invalid, revoked, or lacks "
            "permission. Please verify it at https://console.groq.com/keys and update `.env` or "
            "your Render environment variables.",
        )
    except RateLimitError:
        return (
            False,
            "Groq rate limit reached. Please wait a few seconds and try again, or switch to "
            "a faster model in the options above.",
        )
    except APITimeoutError:
        return (
            False,
            "The request to Groq AI timed out. Please try again in a moment or switch to a faster model.",
        )
    except APIConnectionError:
        return (
            False,
            "Could not connect to Groq servers. Please check your internet connection and try again.",
        )
    except BadRequestError as exc:
        return (
            False,
            f"Groq rejected the request ({_sanitize_error_text(str(exc))}). Try clearing the chat or selecting another model.",
        )
    except InternalServerError:
        return (
            False,
            "Groq AI is temporarily experiencing a server issue. Please try again shortly.",
        )
    except APIStatusError as exc:
        return (
            False,
            f"Groq API returned an error (HTTP {exc.status_code}). Please try again in a moment.",
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"Unexpected error while contacting Groq AI: {_sanitize_error_text(str(exc))}"
