"""Regenerate the iPad app's contract fixtures from the Pydantic source of truth.

    uv run python scripts/ipad_fixtures.py

Serialized exactly as the API serializes (by_alias, JSON mode), so the Swift
decoding tests fail if the wire contract drifts from apps/ipad's mirror of it.
"""

import json
from pathlib import Path

from packages.shared_contracts import schemas as s

OUT = Path(__file__).resolve().parents[1] / "apps/ipad/SpeechdynKit/Tests/SpeechdynKitTests/Fixtures"

FIXTURES = {
    "login": s.LoginResponse(token="tok_abc", user=s.AuthUser(id=1, email="dev@example.com")),
    "models": [
        s.ModelMetadata(id="azure", name="Azure Speech Diarization", short="Azure", description="d", available=True, configured=False),
        s.ModelMetadata(id="diarizen", name="DiariZen", short="DiariZen", description="d", available=True, configured=True),
    ],
    "recordings": [
        s.RecordingSummary(audio_file_id=7, surface="transcript", filename="recording_1", duration_sec=0, created_at="2026-11-28T08:00:00.123456+00:00",
                           has_audio=False, engine_count=0, scored=False, best_wer=None),
        s.RecordingSummary(audio_file_id=3, surface="diarization", filename="call.wav", duration_sec=61.5, created_at="2026-11-27T10:00:00+00:00",
                           has_audio=True, model_count=2, speaker_count=3, done_count=1, failed_count=1),
    ],
    "evaluation": s.DiarizationEvaluation(audio_file_id=3, duration_sec=61.5, upload_ms=420, models=[
        s.DiarizationModelRun(id="diarizen", name="DiariZen", short="DiariZen", description="d",
                              segs=[s.DiarizationSegment(spk=0, s=0.0, e=1.25), s.DiarizationSegment(spk=1, s=1.3, e=2.0)],
                              num_spk=2, status="done", processing_ms=5300),
        s.DiarizationModelRun(id="azure", name="Azure", short="Azure", description="d", status="running"),
    ]),
    "transcripts": [
        s.TranscriptRun(audio_file_id=7, status="done", asr_id="hamsa", mode="online", asr_name="TryHamsa", aligner_name="ctc",
                        text="hello world", source="live", transport="stream",
                        metrics=s.TranscriptMetrics(wer=0.25, cer=0.1, wer_raw=0.3, cer_raw=0.12, mer=0.2, mer_raw=0.25,
                                                    overall=0.2, overall_raw=0.25, ref_word_count=4, hyp_word_count=4,
                                                    sub_count=1, del_count=0, ins_count=0, rtf=None)),
        s.TranscriptRun(audio_file_id=7, status="failed", asr_id="inception-stt", mode="offline", asr_name="Inception-STT",
                        aligner_name="ctc", source="live", transport="chunks", error="gateway 502"),
    ],
    "upload_ack": s.UploadAck(audio_file_id=9, models=[s.QueuedModel(id="diarizen", status="queued")]),
    "reference": s.TranscriptReference(audio_file_id=7, source="script", text="مرحبا hello", word_count=2),
}

OUT.mkdir(parents=True, exist_ok=True)
for name, value in FIXTURES.items():
    if isinstance(value, list):
        data = [item.model_dump(by_alias=True, mode="json") for item in value]
    else:
        data = value.model_dump(by_alias=True, mode="json")
    (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print("wrote", name)
