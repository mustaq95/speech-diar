"""FastAPI application entry point.

Run locally (from repo root):  uv run uvicorn apps.backend_api.main:app --reload --port 8010
"""

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apps.background_worker.transcription import (
    ASR_ENGINES,
    COMPARISON_ASR_IDS,
    default_feed_mode,
    feed_modes,
    transport_for_mode,
    DEFAULT_TRANSCRIPTION_MODE,
    MODE_TO_ASR_ID,
    transport_for,
)
from apps.background_worker.tts import COMPARISON_TTS_IDS, TTS_DELIVERY, TTS_ENGINES
from apps.backend_api import auth
from apps.backend_api.dependencies import get_current_user
from apps.backend_api.routers import (
    evaluations,
    models,
    recordings,
    transcript,
    tts,
    upload,
    voice_clone,
)
from packages.config.logging import configure_logging
from packages.config.settings import get_settings
from packages.database.session import init_db

configure_logging()
settings = get_settings()

app = FastAPI(
    title="Speaker Diarization Evaluation Platform",
    version="0.1.0",
)


@app.on_event("startup")
def _startup() -> None:
    init_db()

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    # The session cookie rides on cross-origin calls from the Vite dev server.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Every router requires a signed-in user, WebSocket routes included. voice_clone
# is the one exception at router level: its routes each take get_current_user
# themselves, because `serve_reference` must stay reachable by the clone pod,
# which has no account (it is protected by an unguessable URL instead).
_signed_in = [Depends(get_current_user)]
app.include_router(auth.router)
app.include_router(upload.router, dependencies=_signed_in)
app.include_router(evaluations.router, dependencies=_signed_in)
app.include_router(models.router, dependencies=_signed_in)
app.include_router(recordings.router, dependencies=_signed_in)
app.include_router(transcript.router, dependencies=_signed_in)
app.include_router(tts.router, dependencies=_signed_in)
app.include_router(voice_clone.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/config")
def frontend_config() -> dict[str, object]:
    """Runtime settings the frontend can pick up without a rebuild.

    The API's own address (VITE_API_BASE_URL) is the one value that must be
    known before the frontend can call this endpoint at all, so it stays a
    build-time setting; everything else here is .env-only, both to set and
    to change later.

    The transcription block reports, per mode, the engine's display name and
    whether it is configured on this host. The panel uses it to render the
    online/offline toggle and disable a side whose engine has no
    credentials/endpoint, instead of offering a run that is certain to fail.
    `defaultTranscriptionMode` is the mode an upload auto-transcribes in and the
    one the toggle starts on; it is not a fallback order, and the other mode
    never runs unless asked for.

    Which mode PRODUCED a given transcript is a different question, answered on
    each TranscriptResult row and never rewritten by config.

    The `transcript` block serves the transcript-evaluation surface everything it
    would otherwise hardcode: the engines it compares, the recorder's sample
    rate, the chunk-interval bounds, and the script controls' options. None of
    those are literals in the frontend — they are .env values, so moving
    environments stays an .env-only change there too.

    Read from the process-wide `settings` captured at import, so changing an
    engine's credentials in .env takes effect on restart — the same contract as
    every other setting here.
    """
    return {
        "pollIntervalMs": settings.frontend_poll_interval_ms,
        "defaultTranscriptionMode": DEFAULT_TRANSCRIPTION_MODE,
        "transcriptionModes": {
            mode: {
                "asrName": ASR_ENGINES[asr_id].name,
                "configured": ASR_ENGINES[asr_id].configured(settings),
            }
            for mode, asr_id in MODE_TO_ASR_ID.items()
        },
        "transcript": {
            # One entry per compared engine, in display order. `transport` is
            # here because the UI must label every figure with it: a streaming
            # engine and a chunked one are not measuring the same thing, and the
            # chunk statistics of the two are not comparable at all.
            "engines": [
                {
                    "asrId": asr_id,
                    "name": ASR_ENGINES[asr_id].name,
                    "mode": ASR_ENGINES[asr_id].mode,
                    # The DEFAULT feed mode and the transport it produces, which
                    # is what a session gets when the operator does not pick.
                    # `feedModes` is what they may pick from -- one entry means
                    # there is no choice to offer and the UI shows no control.
                    "feedMode": default_feed_mode(asr_id),
                    "feedModes": list(feed_modes(asr_id)),
                    # BOTH transports, because the transport is a function of the
                    # mode and the UI has to relabel the moment the operator flips
                    # the control. Sent rather than derived in the browser so the
                    # mapping lives in exactly one place (`transport_for_mode`).
                    "liveTransport": transport_for_mode(asr_id, "live"),
                    "batchTransport": transport_for_mode(asr_id, "batch"),
                    # The default mode's transport. Kept for callers that read one
                    # transport per engine (the scorecard and report fall back to
                    # it when a run predates its own transport column).
                    "transport": (
                        transport_for_mode(asr_id, default_feed_mode(asr_id) or "live")
                        or transport_for(asr_id)
                    ),
                    "configured": ASR_ENGINES[asr_id].configured(settings),
                }
                for asr_id in COMPARISON_ASR_IDS
                if asr_id in ASR_ENGINES
            ],
            "recordSampleRate": settings.live_record_sample_rate,
            "recordBlockSamples": settings.live_record_block_samples,
            "chunkIntervalSec": settings.live_chunk_default_sec,
            # The BATCH path's cut size, which is a different setting from the
            # live one above and only coincidentally equal to it. Sent so a panel
            # showing an engine in batch mode can label the interval it will
            # actually use instead of echoing the live slider.
            "batchSegmentSec": settings.batch_segment_seconds,
            "chunkIntervalMinSec": settings.live_chunk_min_sec,
            "chunkIntervalMaxSec": settings.live_chunk_max_sec,
            "socketOpenTimeoutSec": settings.live_socket_open_timeout_sec,
            "scriptLengthsMin": settings.script_length_options,
            "scriptLanguageMixes": settings.script_language_mix_options,
            "scriptHardCases": settings.script_hard_case_options,
            # Null when no script gateway is configured: the UI then offers the
            # paste-a-reference path only, instead of a Generate button that
            # cannot work.
            "scriptModel": settings.llm_model if settings.llm_chat_url else None,
        },
        "tts": {
            "engines": [
                {
                    "ttsId": tts_id,
                    "name": TTS_ENGINES[tts_id].name,
                    "delivery": TTS_DELIVERY[tts_id],
                    "configured": TTS_ENGINES[tts_id].configured(settings),
                    "voices": TTS_ENGINES[tts_id].voices(settings),
                    "defaultVoice": TTS_ENGINES[tts_id].default_voice(settings),
                    # The subset of `voices` the UI badges as NEW. Same source
                    # as the dropdown itself, so the two cannot disagree.
                    "newVoices": TTS_ENGINES[tts_id].new_voices(settings),
                    # Engine-level synthesis settings, true of every voice this
                    # engine offers. The UI shows them beside the voice picker;
                    # neither gateway exposes per-voice metadata (no
                    # list-voices endpoint exists), so nothing here is
                    # per-voice and the UI must not present it as such.
                    "synthesisParams": TTS_ENGINES[tts_id].synthesis_params(settings),
                }
                for tts_id in COMPARISON_TTS_IDS
                if tts_id in TTS_ENGINES
            ],
            "maxInputChars": settings.tts_max_input_chars,
        },
        # The Clone sub-mode. Deliberately NOT an entry in the tts.engines list
        # above: cloning renders no audio and has no delivery, and a row there
        # would appear in the comparison as an engine that can never produce a
        # clip. What it produces is a speaker name hamsa-tts then uses.
        "voiceClone": {
            "configured": settings.voice_clone_configured,
            # Exactly what .env holds. The pod has no list-dialects route any
            # more than it has a list-voices one, so nothing here is discovered
            # and the UI must not imply it was.
            "dialects": settings.voice_clone_dialect_options,
            "defaultDialect": settings.voice_clone_default_dialect,
            "maxPromptChars": settings.voice_clone_max_prompt_chars,
            # Whether an UPLOADED clip can be cloned from at all. The pod
            # downloads the reference itself, so with no base URL it can resolve,
            # only an already-public URL works -- the UI says which of the two
            # this host is rather than offering a control that always fails.
            "uploadsReachable": bool(settings.voice_clone_public_base_url),
            # The engine a cloned voice becomes usable through, so the UI can
            # name it instead of hardcoding "hamsa-tts".
            "previewTtsId": voice_clone.PREVIEW_TTS_ID,
        },
    }
