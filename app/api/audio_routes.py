import logging
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status

from app.analysis.audio_loader import SUPPORTED_EXTENSIONS
from app.analysis.trackers.factory import list_available_trackers
from app.config import settings
from app.services.audio_service import analyze_audio_file_async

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


@router.get(
    "/trackers",
    status_code=status.HTTP_200_OK,
    summary="List available beat tracking algorithms",
)
def get_trackers():
    return {
        "available_trackers": list_available_trackers(),
        "default_tracker": settings.tracker_backend,
    }


@router.post(
    "/analyze",
    status_code=status.HTTP_200_OK,
    summary="Analyse an audio file and return a beat grid",
)
async def analyze_audio(
    file: UploadFile = File(...),
    tracker: Optional[str] = Query(
        None,
        description="Tracker algorithm to use: 'beat_this' (default) or 'librosa'.",
    ),
):
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided in upload.",
        )

    _validate_extension(file.filename)

    request_id = str(uuid.uuid4())
    upload_path = settings.uploads_dir / f"{request_id}_{file.filename}"

    try:
        _save_upload(file, upload_path)
        result = await analyze_audio_file_async(
            file_path=upload_path,
            track_id=request_id,
            export_click_track=True,
            tracker_name=tracker,
        )

        return {
            "status": "success",
            "track_id": result["track_id"],
            "metadata": result["metadata"],
            "beat_grid": result["beat_grid"].model_dump(),
            "click_track_path": result["click_track_path"],
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except RuntimeError as exc:
        logger.exception("Analysis failed for request %s", request_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    finally:
        if upload_path.exists():
            upload_path.unlink(missing_ok=True)
