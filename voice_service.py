from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# ElevenLabs Instant Voice Cloning (IVC) service
# ---------------------------------------------------------------------------
# Flow:
#   1. Upload reference audio as an IVC voice  →  get voice_id
#   2. Call text-to-speech with that voice_id
#   3. Delete the temporary cloned voice (cleanup)
#
# Required env var / UI input: ELEVENLABS_API_KEY
# Recommended model: eleven_multilingual_v2  (best quality, supports all
#   languages in this app, including Hindi, Telugu, Tamil, Kannada, etc.)
# Fallback model:    eleven_flash_v2_5       (lower latency, same languages)
# ---------------------------------------------------------------------------

ELEVENLABS_BASE_URL = "https://api.elevenlabs.io"

# eleven_multilingual_v2 → best quality; eleven_flash_v2_5 → speed
DEFAULT_MODEL_ID = "eleven_multilingual_v2"

# Languages supported by this app and their BCP-47 / display names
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


def _get_api_key(api_key: str | None = None) -> str:
    """Resolve API key from argument → env var, raise if missing."""
    key = (api_key or "").strip() or os.getenv("ELEVENLABS_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "ElevenLabs API key is required. "
            "Enter it in the sidebar or set the ELEVENLABS_API_KEY environment variable."
        )
    return key


def _headers(api_key: str) -> dict[str, str]:
    return {"xi-api-key": api_key, "Accept": "application/json"}


# ---------------------------------------------------------------------------
# Status / health
# ---------------------------------------------------------------------------

def get_backend_status(api_key: str | None = None) -> dict:
    key = (api_key or "").strip() or os.getenv("ELEVENLABS_API_KEY", "").strip()
    return {
        "backend": "elevenlabs",
        "label": "ElevenLabs IVC",
        "base_url": ELEVENLABS_BASE_URL,
        "model_id": DEFAULT_MODEL_ID,
        "api_key_set": bool(key),
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
    }


async def get_elevenlabs_health(api_key: str | None = None) -> dict:
    """Ping /v1/models to verify the API key and connectivity."""
    import httpx

    try:
        key = _get_api_key(api_key)
    except RuntimeError as exc:
        return {"ready": False, "error": str(exc), **get_backend_status(api_key)}

    url = f"{ELEVENLABS_BASE_URL}/v1/models"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0)) as client:
            response = await client.get(url, headers=_headers(key))
            response.raise_for_status()
        return {"ready": True, "details": "API key valid", **get_backend_status(api_key)}
    except Exception as exc:
        return {"ready": False, "error": str(exc), **get_backend_status(api_key)}


# ---------------------------------------------------------------------------
# Core IVC pipeline
# ---------------------------------------------------------------------------

async def _create_ivc_voice(
    client,
    api_key: str,
    reference_audio_bytes: bytes,
    reference_audio_suffix: str,
    voice_name: str = "temp_cloned_voice",
) -> str:
    """Upload audio sample and create an Instant Voice Clone. Returns voice_id."""
    import httpx

    url = f"{ELEVENLABS_BASE_URL}/v1/voices/add"
    filename = f"reference.{reference_audio_suffix}"
    files = {"files": (filename, io.BytesIO(reference_audio_bytes), f"audio/{reference_audio_suffix}")}
    data = {
        "name": voice_name,
        "description": "Temporary IVC for translation pipeline",
        "remove_background_noise": "false",
    }
    headers = {k: v for k, v in _headers(api_key).items()}  # copy
    # Content-Type is set automatically by httpx for multipart

    response = await client.post(url, headers=headers, data=data, files=files)
    if response.status_code != 200:
        detail = _extract_error_detail(response)
        raise RuntimeError(f"Failed to create IVC voice ({response.status_code}): {detail}")

    voice_id: str = response.json()["voice_id"]
    return voice_id


async def _synthesize_tts(
    client,
    api_key: str,
    text: str,
    voice_id: str,
    model_id: str,
) -> bytes:
    """Call ElevenLabs TTS endpoint and return raw audio bytes (mp3)."""
    url = f"{ELEVENLABS_BASE_URL}/v1/text-to-speech/{voice_id}"
    payload = {
        "text": text,
        "model_id": model_id,
        "output_format": "mp3_44100_128",
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.75,
            "style": 0.0,
            "use_speaker_boost": True,
        },
    }
    headers = {**_headers(api_key), "Content-Type": "application/json", "Accept": "audio/mpeg"}
    response = await client.post(url, headers=headers, json=payload)
    if response.status_code != 200:
        detail = _extract_error_detail(response)
        raise RuntimeError(f"TTS synthesis failed ({response.status_code}): {detail}")
    return response.content


async def _delete_voice(client, api_key: str, voice_id: str) -> None:
    """Best-effort cleanup: delete the temporary cloned voice."""
    try:
        url = f"{ELEVENLABS_BASE_URL}/v1/voices/{voice_id}"
        await client.delete(url, headers=_headers(api_key))
    except Exception:
        pass  # Non-critical cleanup; swallow silently


async def generate_cloned_voice(
    text: str,
    target_language: str,
    reference_audio_path: str | Path,
    reference_transcript: str | None = None,  # kept for API compatibility (unused by ElevenLabs IVC)
    api_key: str | None = None,
    model_id: str | None = None,
) -> bytes:
    """
    Full IVC pipeline:
      1. Read reference audio from disk
      2. Create temporary IVC voice via ElevenLabs API
      3. Generate speech in target_language using that voice
      4. Delete the temporary voice (cleanup)
      5. Return raw audio bytes (MP3)
    """
    import httpx

    resolved_path = Path(reference_audio_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Reference audio file not found: {resolved_path}")

    if target_language not in SUPPORTED_LANGUAGES:
        raise RuntimeError(
            f"Unsupported target language: '{target_language}'. "
            f"Supported: {list(SUPPORTED_LANGUAGES.keys())}"
        )

    key = _get_api_key(api_key)
    chosen_model = (model_id or "").strip() or DEFAULT_MODEL_ID

    audio_bytes = resolved_path.read_bytes()
    suffix = resolved_path.suffix.lstrip(".").lower() or "mp3"

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
        voice_id = await _create_ivc_voice(
            client=client,
            api_key=key,
            reference_audio_bytes=audio_bytes,
            reference_audio_suffix=suffix,
            voice_name=f"ivc_{target_language}",
        )
        try:
            audio = await _synthesize_tts(
                client=client,
                api_key=key,
                text=text,
                voice_id=voice_id,
                model_id=chosen_model,
            )
        finally:
            await _delete_voice(client, key, voice_id)

    return audio


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_error_detail(response) -> str:
    try:
        payload = response.json()
    except Exception:
        return response.text[:600]
    if isinstance(payload, dict):
        detail = payload.get("detail") or payload.get("message") or payload.get("error")
        if detail:
            return str(detail)
    return str(payload)[:600]
