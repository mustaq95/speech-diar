"""Seed a throwaway database for the iPad simulator tests (.github/workflows/ipad.yml).

    UI_TEST_EMAIL=ui@example.com UI_TEST_PASSWORD=... uv run python scripts/ipad_ui_seed.py

Writes one account and one recording per surface, shaped exactly as the
pipelines write them, so the app reads them through the real API routes. No
audio is stored: playback and upload need object storage, which the CI runner
does not have, and the UI tests do not exercise them. Refuses to touch a
database that already has recordings, so it can never run against real data.
"""

import os
import sys

from apps.backend_api.auth import hash_password
from packages.database.models import AudioFile, EvaluationResult, TranscriptReference, TranscriptResult, User
from packages.database.session import SessionLocal, init_db
from packages.shared_contracts.schemas import DiarizationModelRun, DiarizationSegment


def _run(model_id: str, name: str, short: str, segments: list[tuple[int, float, float]]) -> dict:
    run = DiarizationModelRun(
        id=model_id, name=name, short=short, description="seeded for UI tests",
        segs=[DiarizationSegment(spk=spk, s=s, e=e) for spk, s, e in segments],
        num_spk=len({spk for spk, _, _ in segments}),
    )
    return run.model_dump(mode="json", by_alias=True)


def main() -> int:
    email = os.environ["UI_TEST_EMAIL"]
    password = os.environ["UI_TEST_PASSWORD"]
    init_db()
    with SessionLocal() as db:
        if db.query(AudioFile).count():
            print("refusing: this database already has recordings", file=sys.stderr)
            return 1
        user = User(email=email, password_hash=hash_password(password))
        db.add(user)
        db.flush()

        call = AudioFile(owner_id=user.id, filename="board_meeting.wav", duration_sec=30.0,
                         s3_key="ui-seed/board_meeting.wav", surface="diarization")
        db.add(call)
        db.flush()
        db.add_all([
            EvaluationResult(audio_file_id=call.id, model_id="diarizen", status="done", processing_ms=4200,
                             payload=_run("diarizen", "DiariZen", "DiariZen",
                                          [(0, 0.0, 6.2), (1, 6.4, 12.9), (0, 13.0, 13.4), (2, 14.0, 29.5)])),
            EvaluationResult(audio_file_id=call.id, model_id="nemo-clustering", status="done", processing_ms=6100,
                             payload=_run("nemo-clustering", "NeMo Clustering Diarizer", "NeMo",
                                          [(0, 0.1, 6.0), (1, 6.5, 13.2), (1, 14.2, 29.0)])),
            EvaluationResult(audio_file_id=call.id, model_id="azure", status="failed",
                             error="AZURE_SPEECH_KEY and AZURE_SPEECH_REGION must be set"),
        ])

        read = AudioFile(owner_id=user.id, filename="recording_ui_seed", duration_sec=12.0,
                         s3_key="ui-seed/recording.wav", surface="transcript")
        db.add(read)
        db.flush()
        db.add(TranscriptReference(audio_file_id=read.id, source="script",
                                   text="Welcome to the quarterly review. مرحبا بكم في المراجعة"))
        db.add(TranscriptResult(audio_file_id=read.id, asr_id="hamsa", status="done", source="live",
                                transport="stream", text="Welcome to the quarterly review. مرحبا بكم في المراجعه",
                                wer=0.1, cer=0.02, wer_raw=0.2, cer_raw=0.03, mer=0.1, mer_raw=0.2,
                                overall=0.1, overall_raw=0.2, ref_word_count=10, hyp_word_count=10,
                                sub_count=1, del_count=0, ins_count=0))
        db.commit()
    print(f"seeded {email}: 1 diarization recording, 1 transcript recording")
    return 0


if __name__ == "__main__":
    sys.exit(main())
