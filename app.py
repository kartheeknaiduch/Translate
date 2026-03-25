from __future__ import annotations

import asyncio
import tempfile
import uuid
from pathlib import Path

import streamlit as st

from asr_service import get_asr_status, transcribe_audio
from translation_service import SUPPORTED_LANGUAGES, get_translation_status, translate_text
from voice_service import (
    DEFAULT_MODEL_ID,
    generate_cloned_voice,
    get_backend_status,
    get_elevenlabs_health,
)


st.set_page_config(page_title="Voice Clone Translator", layout="wide")

SESSION_DIR = Path(tempfile.gettempdir()) / "voice_translator_streamlit"
SESSION_DIR.mkdir(parents=True, exist_ok=True)

MIME_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
    "ogg": "audio/ogg",
    "webm": "audio/webm",
    "flac": "audio/flac",
}

# ElevenLabs model choices exposed in the UI
ELEVENLABS_MODELS = {
    "eleven_multilingual_v2": "Multilingual v2 — best quality (recommended)",
    "eleven_flash_v2_5": "Flash v2.5 — fastest (~75 ms latency)",
    "eleven_v3": "Eleven v3 — most expressive (74+ languages)",
}

DEFAULTS = {
    "logs": [],
    "transcript_text": "",
    "translated_text": "",
    "output_audio_bytes": None,
    "detected_language": "",
    "reference_transcript_used": "",
    "elevenlabs_api_key": "",
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run_async(coro):
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def reset_results() -> None:
    st.session_state.logs = []
    st.session_state.transcript_text = ""
    st.session_state.translated_text = ""
    st.session_state.output_audio_bytes = None
    st.session_state.detected_language = ""
    st.session_state.reference_transcript_used = ""


def extract_audio_bytes(uploaded_file, recorded_file) -> tuple[bytes | None, str]:
    if recorded_file is not None:
        return recorded_file.getvalue(), "wav"
    if uploaded_file is not None:
        suffix = Path(uploaded_file.name or "").suffix.lstrip(".").lower() or "bin"
        return uploaded_file.getvalue(), suffix
    return None, "bin"


def save_audio_bytes(prefix: str, audio_bytes: bytes, suffix: str) -> Path:
    filename = f"{prefix}_{uuid.uuid4().hex[:8]}.{suffix}"
    output_path = SESSION_DIR / filename
    output_path.write_bytes(audio_bytes)
    return output_path


def audio_mime_type(suffix: str) -> str:
    return MIME_TYPES.get(suffix, "audio/wav")


def append_log(message: str, status_box=None) -> None:
    st.session_state.logs.append(message)
    if status_box is not None:
        status_box.write(message)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def process_pipeline(
    reference_audio_bytes: bytes,
    reference_suffix: str,
    input_audio_bytes: bytes,
    input_suffix: str,
    reference_transcript: str | None,
    target_language: str,
    api_key: str,
    model_id: str,
) -> None:
    reset_results()

    reference_path = save_audio_bytes("reference", reference_audio_bytes, reference_suffix)
    input_path = save_audio_bytes("input", input_audio_bytes, input_suffix)

    with st.status("Running pipeline...", expanded=True) as status_box:
        # --- Reference transcript ---
        resolved_reference_transcript = (reference_transcript or "").strip()
        if resolved_reference_transcript:
            append_log("Using provided reference transcript.", status_box)
        else:
            append_log("Transcribing reference audio...", status_box)
            reference_result = transcribe_audio(reference_path)
            resolved_reference_transcript = reference_result["text"].strip()
            append_log(
                f"Reference transcript ready ({reference_result['language']}).", status_box
            )
        st.session_state.reference_transcript_used = resolved_reference_transcript

        # --- Transcribe input ---
        append_log("Transcribing input audio...", status_box)
        asr_result = transcribe_audio(input_path)
        transcript = asr_result["text"].strip()
        detected_language = asr_result["language"]
        st.session_state.transcript_text = transcript
        st.session_state.detected_language = detected_language
        append_log(
            f"Detected language: {SUPPORTED_LANGUAGES.get(detected_language, detected_language)}.",
            status_box,
        )

        # --- Translate ---
        if detected_language == target_language:
            translated_text = transcript
            append_log("Input already matches target language, skipping translation.", status_box)
        else:
            append_log("Translating...", status_box)
            translation_result = translate_text(transcript, detected_language, target_language)
            translated_text = translation_result.text
            append_log(f"Translation ready via {translation_result.engine}.", status_box)
            if translation_result.pivot_used:
                append_log("Used Hindi pivot for Indic script output.", status_box)
        st.session_state.translated_text = translated_text

        # --- ElevenLabs IVC ---
        append_log("Cloning voice with ElevenLabs IVC...", status_box)
        output_audio = run_async(
            generate_cloned_voice(
                text=translated_text,
                target_language=target_language,
                reference_audio_path=reference_path,
                reference_transcript=resolved_reference_transcript,
                api_key=api_key,
                model_id=model_id,
            )
        )
        st.session_state.output_audio_bytes = output_audio
        append_log("Cloned speech generated successfully (MP3, 44.1 kHz).", status_box)
        status_box.update(label="Pipeline complete ✅", state="complete")


# ---------------------------------------------------------------------------
# Sidebar — system status + API key
# ---------------------------------------------------------------------------

asr_status = get_asr_status()
translation_status = get_translation_status()
backend_status = get_backend_status(st.session_state.elevenlabs_api_key)

with st.sidebar:
    st.header("⚙️ Configuration")

    # ElevenLabs API key input
    api_key_input = st.text_input(
        "ElevenLabs API Key",
        value=st.session_state.elevenlabs_api_key,
        type="password",
        placeholder="Paste your xi-api-key here",
        help="Get your key at elevenlabs.io → Profile → API Key",
    )
    if api_key_input != st.session_state.elevenlabs_api_key:
        st.session_state.elevenlabs_api_key = api_key_input

    if st.button("🔍 Test ElevenLabs connection", use_container_width=True):
        with st.spinner("Checking…"):
            health = run_async(get_elevenlabs_health(st.session_state.elevenlabs_api_key))
        if health["ready"]:
            st.success("ElevenLabs API key is valid ✅")
        else:
            st.error(f"Connection failed: {health['error']}")

    st.divider()
    st.subheader("ASR")
    st.write(f"Engine: `{asr_status['label']}`")
    st.write(f"Model: `{asr_status['model']}`")
    st.write(f"Device: `{asr_status['device']}` / `{asr_status['compute_type']}`")
    if asr_status["ready"]:
        st.success("ASR ready")
    else:
        st.error(asr_status["error"])

    st.divider()
    st.subheader("Translation")
    st.write(f"Primary: `{translation_status['label']}`")
    st.write(f"Fallback: `{translation_status['fallback']}`")
    st.write(f"Device: `{translation_status['device']}`")
    if translation_status["ready"]:
        st.success("Translation ready")
    else:
        st.error(translation_status["error"])

    st.divider()
    st.subheader("TTS — ElevenLabs")
    st.write(f"Model: `{backend_status['model_id']}`")
    api_key_indicator = "✅ set" if backend_status["api_key_set"] else "❌ not set"
    st.write(f"API key: {api_key_indicator}")
    st.caption(
        "ElevenLabs Instant Voice Cloning (IVC) is used for zero-shot voice cloning. "
        "Starter plan or above is required. "
        "Obtain your API key at elevenlabs.io → Profile → API Keys."
    )

    st.divider()
    st.caption("ASR and Translation run via Google's free cloud APIs — no API key or local model needed.")


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

st.title("🎙️ Real-Time Multilingual Voice Cloning")
st.caption(
    "Transcription via Google Web Speech API · Translation via Google Translate · "
    "Voice cloning via ElevenLabs Instant Voice Cloning (IVC)"
)

left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Reference Voice")
    reference_upload = st.file_uploader(
        "Upload reference audio",
        type=["wav", "mp3", "m4a", "ogg", "webm", "flac"],
        key="reference_upload",
    )
    reference_record = st.audio_input("Or record reference audio", key="reference_record")
    reference_transcript = st.text_area(
        "Optional reference transcript",
        value=st.session_state.reference_transcript_used,
        placeholder="Leave blank to auto-transcribe the reference sample.",
        height=120,
    )
    reference_audio_bytes, reference_suffix = extract_audio_bytes(reference_upload, reference_record)
    if reference_audio_bytes:
        st.audio(reference_audio_bytes, format=audio_mime_type(reference_suffix))

with right_col:
    st.subheader("Input Speech & Settings")
    input_upload = st.file_uploader(
        "Upload input audio",
        type=["wav", "mp3", "m4a", "ogg", "webm", "flac"],
        key="input_upload",
    )
    input_record = st.audio_input("Or record input audio", key="input_record")

    # Language selector — grouped for readability
    target_language = st.selectbox(
        "Target language",
        options=list(SUPPORTED_LANGUAGES.keys()),
        format_func=lambda code: f"{SUPPORTED_LANGUAGES[code]} ({code})",
    )

    # ElevenLabs model selector
    selected_model = st.selectbox(
        "ElevenLabs TTS model",
        options=list(ELEVENLABS_MODELS.keys()),
        format_func=lambda m: ELEVENLABS_MODELS[m],
        index=0,
        help="Multilingual v2 gives the best quality. Flash v2.5 is fastest.",
    )

    input_audio_bytes, input_suffix = extract_audio_bytes(input_upload, input_record)
    if input_audio_bytes:
        st.audio(input_audio_bytes, format=audio_mime_type(input_suffix))

    st.text_area(
        "Transcription (auto-filled)",
        value=st.session_state.transcript_text,
        height=100,
        disabled=True,
    )

    if st.button("🚀 Translate & Clone", type="primary", use_container_width=True):
        if not st.session_state.elevenlabs_api_key:
            st.error("Please enter your ElevenLabs API key in the sidebar.")
        elif not reference_audio_bytes:
            st.error("Reference audio is required.")
        elif not input_audio_bytes:
            st.error("Input audio is required.")
        else:
            try:
                process_pipeline(
                    reference_audio_bytes=reference_audio_bytes,
                    reference_suffix=reference_suffix,
                    input_audio_bytes=input_audio_bytes,
                    input_suffix=input_suffix,
                    reference_transcript=reference_transcript,
                    target_language=target_language,
                    api_key=st.session_state.elevenlabs_api_key,
                    model_id=selected_model,
                )
                st.success("Voice cloning pipeline completed.")
            except Exception as exc:
                append_log(f"Failed: {exc}")
                st.error(str(exc))


# ---------------------------------------------------------------------------
# Output section
# ---------------------------------------------------------------------------

st.divider()
st.subheader("🔊 Generated Output")

detected_label = SUPPORTED_LANGUAGES.get(
    st.session_state.detected_language, st.session_state.detected_language or "n/a"
)
st.write(f"Detected source language: **{detected_label}**")

if st.session_state.translated_text:
    st.text_area(
        "Translated text",
        value=st.session_state.translated_text,
        height=100,
        disabled=True,
    )

if st.session_state.output_audio_bytes:
    st.audio(st.session_state.output_audio_bytes, format="audio/mpeg")

    target_lang_name = SUPPORTED_LANGUAGES.get(target_language, target_language)
    st.download_button(
        label=f"⬇️ Download cloned audio ({target_lang_name}.mp3)",
        data=st.session_state.output_audio_bytes,
        file_name=f"cloned_voice_{target_language}.mp3",
        mime="audio/mpeg",
        use_container_width=True,
    )
else:
    st.info("Run the pipeline to generate cloned audio.")

# ---------------------------------------------------------------------------
# Status logs
# ---------------------------------------------------------------------------

st.subheader("📋 Status Logs")
if st.session_state.logs:
    for log in st.session_state.logs:
        st.write(f"- {log}")
else:
    st.write("Ready.")
