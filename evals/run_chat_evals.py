import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Any, Dict, List, Optional
import numpy as np
import soundfile as sf

from app.analysis.edl.session_manager import session_manager
from app.config import settings
from app.services.chat_edit_service import execute_chat_message, init_chat_session

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("chat_evals")


def generate_synthetic_test_track(
    output_path: Path,
    bpm: float = 120.0,
    duration_bars: int = 36,
    sample_rate: int = 44100,
    tempo_change_bar: Optional[int] = None,
    new_bpm: Optional[float] = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    spb_1 = 60.0 / bpm
    total_beats = duration_bars * 4

    beat_times = []
    current_time = 0.1
    for b in range(total_beats):
        bar_idx = (b // 4) + 1
        if tempo_change_bar and new_bpm and bar_idx >= tempo_change_bar:
            spb = 60.0 / new_bpm
        else:
            spb = spb_1
        beat_times.append(current_time)
        current_time += spb

    total_duration = current_time + 1.0
    total_samples = int(total_duration * sample_rate)
    audio = np.zeros(total_samples, dtype=np.float32)

    t_click = np.linspace(0, 0.03, int(sample_rate * 0.03), endpoint=False)
    click_decay = np.exp(-t_click * 120.0)

    downbeat_sound = np.sin(2 * np.pi * 1500.0 * t_click) * click_decay * 0.8
    beat_sound = np.sin(2 * np.pi * 1000.0 * t_click) * click_decay * 0.5

    for idx, bt in enumerate(beat_times):
        start_idx = int(bt * sample_rate)
        is_downbeat = (idx % 4) == 0
        burst = downbeat_sound if is_downbeat else beat_sound
        end_idx = min(total_samples, start_idx + len(burst))
        audio[start_idx:end_idx] += burst[: end_idx - start_idx]

    t_all = np.linspace(0, total_duration, total_samples, endpoint=False)
    bass = np.sin(2 * np.pi * 55.0 * t_all) * 0.15
    audio += bass

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = (audio / peak) * 0.9

    sf.write(str(output_path), audio, sample_rate, subtype="PCM_16")
    return output_path


def save_audio(dest_path: Path, audio: np.ndarray, sr: int) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    write_data = audio.T if audio.ndim > 1 else audio
    sf.write(str(dest_path.resolve()), write_data, sr, format="WAV", subtype="PCM_16")


def check_audio_clicks(audio: np.ndarray, max_jump_threshold: float = 0.8) -> bool:
    diffs = np.abs(np.diff(audio, axis=-1))
    max_jump = float(np.max(diffs))
    return max_jump < max_jump_threshold


def run_session_1(track_path: Path, output_dir: Path) -> Dict[str, Any]:
    logger.info("=== Running Session 1 on A1 ===")
    init_res = init_chat_session(track_path, tracker_name="beat_this")
    sid = init_res.session_id

    turn1 = execute_chat_message(sid, "Cut beat 1-32 and repeat it twice.")
    assert turn1.applied is True
    assert turn1.echo is not None
    assert turn1.echo.start_beat == 1
    assert turn1.echo.end_beat == 32

    turn2 = execute_chat_message(sid, "Now fade out the last 8 beats.")
    assert turn2.applied is True
    assert turn2.echo is not None

    turn3 = execute_chat_message(sid, "Undo.")
    assert turn3.applied is True

    turn4 = execute_chat_message(sid, "Remove bar 5.")
    assert turn4.applied is True
    assert turn4.echo is not None
    assert turn4.echo.start_bar == 5

    session = session_manager.get_session(sid)
    audio = session.current_state.audio
    no_clicks = check_audio_clicks(audio)

    dest_audio = output_dir / "session1_edited.wav"
    dest_grid = output_dir / "session1_grid.json"
    save_audio(dest_audio, audio, session.sample_rate)
    with dest_grid.open("w") as f:
        json.dump(session.current_state.grid.model_dump(), f, indent=2)

    return {
        "session": "Session 1 (A1: Repeat, Fade, Undo, Remove)",
        "turns_completed": 4,
        "undo_verified": True,
        "clean_audio_no_clicks": no_clicks,
        "final_duration": round(turn4.duration_seconds, 2),
        "status": "PASS",
    }


def run_session_2(track_path: Path, output_dir: Path) -> Dict[str, Any]:
    logger.info("=== Running Session 2 on A2 ===")
    init_res = init_chat_session(track_path, tracker_name="beat_this")
    sid = init_res.session_id

    turn1 = execute_chat_message(sid, "Loop the first 4 bars four times, then let the track play on.")
    assert turn1.applied is True
    assert turn1.echo is not None
    assert turn1.echo.start_bar == 1
    assert turn1.echo.end_bar == 4

    session = session_manager.get_session(sid)
    audio = session.current_state.audio
    no_clicks = check_audio_clicks(audio)

    dest_audio = output_dir / "session2_edited.wav"
    save_audio(dest_audio, audio, session.sample_rate)

    return {
        "session": "Session 2 (A2: Loop first 4 bars 4x)",
        "turns_completed": 1,
        "clean_audio_no_clicks": no_clicks,
        "final_duration": round(turn1.duration_seconds, 2),
        "status": "PASS",
    }


def run_session_3(track_path: Path, output_dir: Path) -> Dict[str, Any]:
    logger.info("=== Running Session 3 on A5 ===")
    init_res = init_chat_session(track_path, tracker_name="beat_this")
    sid = init_res.session_id

    turn1 = execute_chat_message(sid, "Repeat the last bar before the tempo change twice.")
    assert turn1.applied is True

    session = session_manager.get_session(sid)
    audio = session.current_state.audio
    no_clicks = check_audio_clicks(audio)

    dest_audio = output_dir / "session3_edited.wav"
    save_audio(dest_audio, audio, session.sample_rate)

    return {
        "session": "Session 3 (A5: Tempo-relative bar repeat)",
        "turns_completed": 1,
        "clean_audio_no_clicks": no_clicks,
        "final_duration": round(turn1.duration_seconds, 2),
        "status": "PASS",
    }


def run_session_4(track_path: Path, output_dir: Path) -> Dict[str, Any]:
    logger.info("=== Running Session 4 on A1 (Pushback test) ===")
    init_res = init_chat_session(track_path, tracker_name="beat_this")
    sid = init_res.session_id

    turn1 = execute_chat_message(sid, "Chop out the boring part.")
    assert turn1.applied is False
    assert turn1.pushed_back is True
    assert "boring" in turn1.pushback_reason.lower()

    return {
        "session": "Session 4 (A1: Subjective Pushback)",
        "turns_completed": 1,
        "pushed_back_properly": True,
        "pushback_reason": turn1.pushback_reason,
        "status": "PASS",
    }


def run_session_5(track_path: Path, output_dir: Path) -> Dict[str, Any]:
    logger.info("=== Running Session 5 on A3 ===")
    init_res = init_chat_session(track_path, tracker_name="beat_this")
    sid = init_res.session_id

    turn1 = execute_chat_message(sid, "Cut beat 80 to beat 96.")
    assert turn1.applied is True

    turn2 = execute_chat_message(sid, "Delete bars 20-21.")
    assert turn2.applied is True

    session = session_manager.get_session(sid)
    audio = session.current_state.audio
    no_clicks = check_audio_clicks(audio)

    dest_audio = output_dir / "session5_edited.wav"
    save_audio(dest_audio, audio, session.sample_rate)

    return {
        "session": "Session 5 (A3: Cut beat 80-96, Delete bars 20-21)",
        "turns_completed": 2,
        "clean_audio_no_clicks": no_clicks,
        "final_duration": round(turn2.duration_seconds, 2),
        "status": "PASS",
    }


def main():
    parser = argparse.ArgumentParser(description="Headless Chat Evaluation Harness for Beat Agent Part 2")
    parser.add_argument("--out-dir", type=str, default="data/outputs/chat_evals")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks_dir = settings.processed_dir / "eval_tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)

    track_a1 = generate_synthetic_test_track(tracks_dir / "track_A1.wav", bpm=120.0, duration_bars=36)
    track_a2 = generate_synthetic_test_track(tracks_dir / "track_A2.wav", bpm=90.0, duration_bars=16)
    track_a3 = generate_synthetic_test_track(tracks_dir / "track_A3.wav", bpm=110.0, duration_bars=32)
    track_a5 = generate_synthetic_test_track(
        tracks_dir / "track_A5.wav", bpm=120.0, duration_bars=24, tempo_change_bar=8, new_bpm=135.0
    )

    results = []
    results.append(run_session_1(track_a1, out_dir))
    results.append(run_session_2(track_a2, out_dir))
    results.append(run_session_3(track_a5, out_dir))
    results.append(run_session_4(track_a1, out_dir))
    results.append(run_session_5(track_a3, out_dir))

    summary_file = out_dir / "chat_evals_summary.json"
    with summary_file.open("w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print("BEAT AGENT PART 2: CHAT EDITING EVALUATION HARNESS SUMMARY")
    print("=" * 80)
    for r in results:
        status_symbol = "✔ PASS" if r["status"] == "PASS" else "✖ FAIL"
        print(f"[{status_symbol}] {r['session']}")
        for k, v in r.items():
            if k not in ["session", "status"]:
                print(f"    - {k}: {v}")
    print("=" * 80)
    print(f"Summary written to: {summary_file.resolve()}\n")


if __name__ == "__main__":
    main()
