import asyncio
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf

from app.analysis.audio_loader import load_audio
from app.analysis.preprocessing import preprocess_for_analysis
from app.analysis.beat_tracker import track_beats
from app.analysis.grid_builder import build_beat_grid
from app.analysis.click_export import generate_click_track
from app.config import settings

logger = logging.getLogger(__name__)


def _persist_click_track(
    click_audio: np.ndarray,
    sample_rate: int,
    track_id: str,
) -> Path:
    output_path = settings.outputs_dir / f"{track_id}_click.wav"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), click_audio, sample_rate)
    return output_path


def analyze_audio_file(
    file_path: Path,
    track_id: Optional[str] = None,
    export_click_track: bool = True,
    tracker_name: Optional[str] = None,
) -> Dict[str, Any]:
    effective_track_id = track_id or str(uuid.uuid4())

    loaded = load_audio(file_path)
    preprocessed = preprocess_for_analysis(
        mono_audio=loaded.mono,
        sample_rate=loaded.metadata.sample_rate,
    )

    beat_result = track_beats(
        audio=preprocessed.audio,
        sample_rate=preprocessed.sample_rate,
        tracker_name=tracker_name,
    )

    beat_grid = build_beat_grid(
        track_id=effective_track_id,
        duration=loaded.metadata.duration,
        bpm=beat_result.bpm,
        beat_times=beat_result.beat_times,
        confidence=beat_result.confidence,
        downbeat_times=beat_result.downbeat_times,
        tracker_name=beat_result.tracker,
        tracker_version=beat_result.tracker_version,
        detection_metadata=beat_result.metadata,
    )

    click_track_path: Optional[str] = None
    if export_click_track and len(beat_result.beat_times) > 0:
        click_audio = generate_click_track(
            original_audio=loaded.mono,
            sample_rate=loaded.metadata.sample_rate,
            beat_times=beat_result.beat_times,
            downbeat_times=beat_grid.downbeat_times,
        )
        saved = _persist_click_track(
            click_audio,
            loaded.metadata.sample_rate,
            effective_track_id,
        )
        click_track_path = str(saved)

    return {
        "track_id": effective_track_id,
        "beat_grid": beat_grid,
        "click_track_path": click_track_path,
        "metadata": {
            "duration": float(loaded.metadata.duration),
            "sample_rate": int(loaded.metadata.sample_rate),
            "num_channels": int(loaded.metadata.num_channels),
            "bit_depth": loaded.metadata.bit_depth,
            "format": str(loaded.metadata.format),
            "is_silent": bool(preprocessed.is_silent),
            "rms_db": round(float(preprocessed.rms_db), 2),
            "tracker": beat_result.tracker,
        },
    }


async def analyze_audio_file_async(
    file_path: Path,
    track_id: Optional[str] = None,
    export_click_track: bool = True,
    tracker_name: Optional[str] = None,
) -> Dict[str, Any]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None,
        lambda: analyze_audio_file(
            file_path=file_path,
            track_id=track_id,
            export_click_track=export_click_track,
            tracker_name=tracker_name,
        ),
    )
