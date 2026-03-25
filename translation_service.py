from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import lru_cache

# ---------------------------------------------------------------------------
# Translation — Google Translate via googletrans 4.x
# ---------------------------------------------------------------------------
# ✅ No local model download   ✅ No GPU   ✅ No API key needed
# Uses the same free Google Translate endpoint as translate.google.com.
#
# Install:
#   pip install googletrans==4.0.2
#
# Note: googletrans 4.x uses async internally. We wrap it synchronously
# so the rest of the app (Streamlit) doesn't need to change.
# ---------------------------------------------------------------------------

# Languages supported by this app
# Keys must match GOOGLE_ASR_LANGUAGE_CODES in asr_service.py
SUPPORTED_LANGUAGES: dict[str, str] = {
    # South Indian
    "te": "Telugu",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    # North Indian
    "hi": "Hindi",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    # Global
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "zh": "Chinese (Mandarin)",
    "ar": "Arabic",
    "pt": "Portuguese",
}

# googletrans uses slightly different codes for a few languages
_GOOGLETRANS_CODE_MAP: dict[str, str] = {
    "zh": "zh-cn",   # simplified Chinese
    "pa": "pa",      # Punjabi — supported
}


def _gt_code(lang: str) -> str:
    """Map our 2-char code to googletrans dest/src code."""
    return _GOOGLETRANS_CODE_MAP.get(lang, lang)


@dataclass
class TranslationResult:
    text: str
    engine: str
    pivot_used: bool = False


def _module_available(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


def get_translation_status() -> dict:
    missing = []
    if not _module_available("googletrans"):
        missing.append("googletrans==4.0.2")
    return {
        "ready": not missing,
        "label": "Google Translate",
        "fallback": "n/a (single engine)",
        "device": "cloud",
        "missing_packages": missing,
        "error": "" if not missing else f"missing packages: {', '.join(missing)}",
    }


def _run_async(coro):
    """Run an async coroutine synchronously, compatible with any event-loop state."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Inside a running loop (e.g. Streamlit's async runner) —
            # create a fresh loop in a thread executor instead
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


async def _do_translate(text: str, src: str, dest: str) -> str:
    """Async translation call — googletrans 4.x is async-native."""
    from googletrans import Translator

    # Use translate.googleapis.com for more stable token-free access
    async with Translator(service_urls=["translate.googleapis.com"]) as translator:
        result = await translator.translate(text, src=_gt_code(src), dest=_gt_code(dest))
        return result.text.strip()


def translate_text(text: str, source_lang: str, target_lang: str) -> TranslationResult:
    """
    Translate text using Google Translate (free, no API key).

    Parameters
    ----------
    text         : source text to translate
    source_lang  : 2-char source language code (e.g. 'en', 'hi')
    target_lang  : 2-char target language code (e.g. 'te', 'ta')

    Returns
    -------
    TranslationResult(text, engine, pivot_used)
    """
    status = get_translation_status()
    if not status["ready"]:
        raise RuntimeError(status["error"])

    if source_lang not in SUPPORTED_LANGUAGES:
        raise RuntimeError(f"Unsupported source language: '{source_lang}'")
    if target_lang not in SUPPORTED_LANGUAGES:
        raise RuntimeError(f"Unsupported target language: '{target_lang}'")
    if source_lang == target_lang:
        return TranslationResult(text=text, engine="identity")

    try:
        translated = _run_async(_do_translate(text, source_lang, target_lang))
        if not translated:
            raise RuntimeError("Google Translate returned an empty result.")
        return TranslationResult(text=translated, engine="Google Translate")
    except Exception as exc:
        raise RuntimeError(
            f"Google Translate failed for {source_lang}→{target_lang}: {exc}"
        ) from exc
