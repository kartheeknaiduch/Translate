from __future__ import annotations

import io
from pathlib import Path

# ---------------------------------------------------------------------------
# ASR — Google Web Speech API via the SpeechRecognition library
# ---------------------------------------------------------------------------
# ✅ No local model download   ✅ No GPU   ✅ No API key needed
# Uses the same free Google Speech endpoint that google.com/inputtools uses.
#
# Install:
#   pip install SpeechRecognition pydub
#
# pydub converts mp3 / m4a / ogg / webm / flac → PCM WAV before sending.
# It needs ffmpeg on PATH:
#   Ubuntu/Debian : sudo apt install ffmpeg
#   macOS         : brew install ffmpeg
#   Windows       : https://ffmpeg.org/download.html  (add bin/ to PATH)
# ---------------------------------------------------------------------------

# Google BCP-47 codes → our 2-char app codes
GOOGLE_ASR_LANGUAGE_CODES: dict[str, str] = {
    "en": "en-IN",   # Indian-accented English
    "hi": "hi-IN",
    "te": "te-IN",
    "ta": "ta-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "bn": "bn-IN",
    "mr": "mr-IN",
    "gu": "gu-IN",
    "pa": "pa-IN",
    "es": "es-ES",
    "fr": "fr-FR",
    "de": "de-DE",
    "ja": "ja-JP",
    "zh": "zh-CN",
    "ar": "ar-SA",
    "pt": "pt-PT",
}

_BCP47_PREFIX_TO_CODE: dict[str, str] = {
    bcp47.split("-")[0]: code
    for code, bcp47 in GOOGLE_ASR_LANGUAGE_CODES.items()
}

SUPPORTED_ASR_LANGUAGES = set(GOOGLE_ASR_LANGUAGE_CODES.keys())


def _module_available(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


def get_asr_status() -> dict:
    missing = []
    if not _module_available("speech_recognition"):
        missing.append("SpeechRecognition")
    if not _module_available("pydub"):
        missing.append("pydub")
    return {
        "ready": not missing,
        "label": "Google Web Speech API",
        "model": "google-web-speech (free, no key required)",
        "device": "cloud",
        "compute_type": "n/a",
        "missing_packages": missing,
        "error": "" if not missing else f"missing packages: {', '.join(missing)}",
    }


def _to_wav_bytes(audio_path: Path) -> bytes:
    """Convert any pydub-supported format to 16 kHz mono 16-bit PCM WAV."""
    from pydub import AudioSegment

    suffix = audio_path.suffix.lstrip(".").lower()
    fmt_map = {
        "mp3": "mp3", "m4a": "mp4", "ogg": "ogg",
        "webm": "webm", "flac": "flac", "wav": "wav",
    }
    fmt = fmt_map.get(suffix, "wav")

    raw = audio_path.read_bytes()
    audio = AudioSegment.from_file(io.BytesIO(raw), format=fmt)
    # Google Speech works best at 16 kHz mono 16-bit
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)

    buf = io.BytesIO()
    audio.export(buf, format="wav")
    return buf.getvalue()


def transcribe_audio(
    audio_path: str | Path,
    language_hint: str | None = None,
) -> dict:
    """
    Transcribe audio using the free Google Web Speech API.

    Parameters
    ----------
    audio_path    : path to the audio file (wav / mp3 / m4a / ogg / webm / flac)
    language_hint : optional 2-char code (e.g. 'hi', 'te') to steer recognition

    Returns
    -------
    dict(text, language, duration)
    """
    import speech_recognition as sr

    status = get_asr_status()
    if not status["ready"]:
        raise RuntimeError(status["error"])

    resolved_path = Path(audio_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Audio file not found: {resolved_path}")

    wav_bytes = _to_wav_bytes(resolved_path)

    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    recognizer.dynamic_energy_threshold = True

    with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
        audio_data = recognizer.record(source)

    # Determine language trial order
    if language_hint and language_hint in GOOGLE_ASR_LANGUAGE_CODES:
        langs_to_try = [GOOGLE_ASR_LANGUAGE_CODES[language_hint]]
        if language_hint != "en":
            langs_to_try.append("en-IN")   # English fallback
    else:
        # Sensible defaults — covers most Indian + global use cases
        langs_to_try = ["en-IN", "hi-IN", "te-IN", "ta-IN", "kn-IN", "ml-IN"]

    last_error: Exception | None = None
    for bcp47 in langs_to_try:
        try:
            text: str = recognizer.recognize_google(audio_data, language=bcp47)
            if text and text.strip():
                our_code = _BCP47_PREFIX_TO_CODE.get(bcp47.split("-")[0], "en")
                # Rough duration estimate from raw PCM bytes
                duration_sec = max(0.0, (len(wav_bytes) - 44) / (16000 * 2))
                return {
                    "text": text.strip(),
                    "language": our_code,
                    "duration": round(duration_sec, 2),
                }
        except sr.UnknownValueError:
            last_error = Exception("Speech not understood")
            continue
        except sr.RequestError as exc:
            raise RuntimeError(
                f"Google Speech API request failed: {exc}. "
                "Check your internet connection."
            ) from exc

    raise RuntimeError(
        "Google Speech API could not understand the audio. "
        "Try speaking more clearly or reducing background noise. "
        f"(Last attempt: {last_error})"
    )
