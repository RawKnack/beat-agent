import asyncio
import logging
import uuid
from pathlib import Path
from typing import Optional

from app.analysis.audio_loader import load_audio
from app.analysis.preprocessing import preprocess_for_analysis
from app.analysis.sync.engine import compute_synchronization
from app.analysis.sync.renderer import render_synchronized_audio
from app.schemas.sync import SyncResult, SyncStatus
from app.services.audio_service import analyze_audio_file

logger = logging.getLogger(__name__)


def synchronize_audio_files(
    path_a: Path,
    path_b: Path,
    anchor_bar_a: Optional[int] = None,
    anchor_bar_b: Optional[int] = None,
    tracker_name: Optional[str] = None,
    render_preview: bool = True,
) -> SyncResult:
    sync_id = str(uuid.uuid4())
    logger.info("Starting synchronization: %s and %s (id=%s)", path_a.name, path_b.name, sync_id)

    analysis_a = analyze_audio_file(
        file_path=path_a,
        tracker_name=tracker_name,
        export_click_track=False,
    )
    analysis_b = analyze_audio_file(
        file_path=path_b,
        tracker_name=tracker_name,
        export_click_track=False,
    )

    grid_a = analysis_a["beat_grid"]
    grid_b = analysis_b["beat_grid"]

    sync_result = compute_synchronization(
        grid_a=grid_a,
        grid_b=grid_b,
        anchor_bar_a=anchor_bar_a,
        anchor_bar_b=anchor_bar_b,
    )

    if render_preview and sync_result.status in (
        SyncStatus.SYNCHRONIZED,
        SyncStatus.SYNCHRONIZATION_POSSIBLE,
        SyncStatus.LOW_CONFIDENCE,
    ):
        loaded_a = load_audio(path_a)
        loaded_b = load_audio(path_b)

        sr_a = loaded_a.metadata.sample_rate
        pre_a = preprocess_for_analysis(loaded_a.mono, sr_a)
        pre_b = preprocess_for_analysis(loaded_b.mono, loaded_b.metadata.sample_rate, target_sr=sr_a)

        preview_path = render_synchronized_audio(
            audio_a=pre_a.audio,
            audio_b=pre_b.audio,
            sample_rate=sr_a,
            stretch_ratio=sync_result.applied_stretch_ratio,
            offset_seconds=sync_result.applied_offset_seconds,
            sync_id=sync_id,
        )
        sync_result.preview_audio_path = str(preview_path)
        sync_result.preview_audio_url = f"/api/v1/audio/sync-preview/{sync_id}"

    return sync_result


async def synchronize_audio_files_async(
    path_a: Path,
    path_b: Path,
    anchor_bar_a: Optional[int] = None,
    anchor_bar_b: Optional[int] = None,
    tracker_name: Optional[str] = None,
    render_preview: bool = True,
) -> SyncResult:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None,
        lambda: synchronize_audio_files(
            path_a=path_a,
            path_b=path_b,
            anchor_bar_a=anchor_bar_a,
            anchor_bar_b=anchor_bar_b,
            tracker_name=tracker_name,
            render_preview=render_preview,
        ),
    )
