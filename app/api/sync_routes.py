import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse

from app.analysis.audio_loader import SUPPORTED_EXTENSIONS
from app.config import settings
from app.services.sync_service import synchronize_audio_files_async

logger = logging.getLogger(__name__)

router = APIRouter()


def _validate_extension(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file extension '{suffix}'. "
                f"Accepted: {sorted(SUPPORTED_EXTENSIONS)}"
            ),
        )


def _save_upload(upload: UploadFile, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as buffer:
        shutil.copyfileobj(upload.file, buffer)


@router.post(
    "/synchronize",
    status_code=status.HTTP_200_OK,
    summary="Synchronize Track B to reference Track A",
)
async def synchronize_audio(
    file_a: UploadFile = File(..., description="Reference master Track A"),
    file_b: UploadFile = File(..., description="Slave Track B to synchronize with Track A"),
    anchor_bar_a: Optional[int] = Query(None, description="Anchor bar on Track A to align downbeats onto"),
    anchor_bar_b: Optional[int] = Query(None, description="Anchor bar on Track B to align from"),
    tracker: Optional[str] = Query(None, description="Tracker algorithm to use: 'beat_this' or 'librosa'"),
    render_preview: bool = Query(True, description="Whether to render mixed audio preview"),
):
    if not file_a.filename or not file_b.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Both files must have valid filenames.",
        )

    _validate_extension(file_a.filename)
    _validate_extension(file_b.filename)

    request_id = str(uuid.uuid4())
    upload_path_a = settings.uploads_dir / f"{request_id}_a_{file_a.filename}"
    upload_path_b = settings.uploads_dir / f"{request_id}_b_{file_b.filename}"

    try:
        _save_upload(file_a, upload_path_a)
        _save_upload(file_b, upload_path_b)

        sync_result = await synchronize_audio_files_async(
            path_a=upload_path_a,
            path_b=upload_path_b,
            anchor_bar_a=anchor_bar_a,
            anchor_bar_b=anchor_bar_b,
            tracker_name=tracker,
            render_preview=render_preview,
        )

        return {
            "status": "success",
            "sync_result": sync_result.model_dump(),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except RuntimeError as exc:
        logger.exception("Synchronization failed for request %s", request_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    finally:
        if upload_path_a.exists():
            upload_path_a.unlink(missing_ok=True)
        if upload_path_b.exists():
            upload_path_b.unlink(missing_ok=True)


_SYNC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@router.get(
    "/sync-preview/{sync_id}",
    status_code=status.HTTP_200_OK,
    summary="Stream or download the rendered two-track synchronized WAV mix",
)
async def get_sync_preview(sync_id: str):
    if not _SYNC_ID_RE.match(sync_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid sync_id format.",
        )

    preview_path = settings.outputs_dir / f"{sync_id}_synced.wav"
    if not preview_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Synchronized preview '{sync_id}' not found.",
        )

    return FileResponse(
        path=preview_path,
        media_type="audio/wav",
        filename=f"beat_matched_{sync_id}.wav",
    )
