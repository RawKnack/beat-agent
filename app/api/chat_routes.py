import shutil
import uuid
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse

from app.analysis.audio_loader import SUPPORTED_EXTENSIONS
from app.analysis.edl.session_manager import session_manager
from app.config import settings
from app.schemas.edl import ChatEditRequest, ChatEditResponse, SessionInitResponse
from app.services.chat_edit_service import execute_chat_message, init_chat_session

router = APIRouter()


def _validate_extension(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension '{suffix}'. Accepted: {sorted(SUPPORTED_EXTENSIONS)}",
        )


def _save_upload(upload: UploadFile, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as buffer:
        shutil.copyfileobj(upload.file, buffer)


@router.post(
    "/init",
    status_code=status.HTTP_201_CREATED,
    response_model=SessionInitResponse,
    summary="Initialize an interactive chat editing session with audio upload",
)
async def init_session_endpoint(
    file: UploadFile = File(..., description="Audio file (WAV, MP3, FLAC)"),
    tracker: Optional[str] = Query(None, description="Tracker algorithm ('beat_this' or 'librosa')"),
):
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded file must have a filename.",
        )
    _validate_extension(file.filename)

    unique_id = str(uuid.uuid4())
    upload_path = settings.uploads_dir / f"chat_{unique_id}_{file.filename}"
    _save_upload(file, upload_path)

    try:
        response = init_chat_session(upload_path, tracker_name=tracker)
        return response
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to initialize editing session: {str(exc)}",
        )


@router.post(
    "/edit",
    status_code=status.HTTP_200_OK,
    response_model=ChatEditResponse,
    summary="Send a natural language musical edit command to the Beat Agent",
)
def edit_endpoint(request: ChatEditRequest):
    return execute_chat_message(request.session_id, request.message)


@router.post(
    "/undo",
    status_code=status.HTTP_200_OK,
    response_model=ChatEditResponse,
    summary="Undo the last applied edit in the current session",
)
def undo_endpoint(session_id: str = Query(..., description="ID of the active session")):
    return execute_chat_message(session_id, "undo")


@router.post(
    "/redo",
    status_code=status.HTTP_200_OK,
    response_model=ChatEditResponse,
    summary="Redo the previously undone edit in the current session",
)
def redo_endpoint(session_id: str = Query(..., description="ID of the active session")):
    return execute_chat_message(session_id, "redo")


@router.get(
    "/session/{session_id}",
    status_code=status.HTTP_200_OK,
    summary="Get current state of an editing session",
)
def get_session_state(session_id: str):
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return {
        "session_id": session_id,
        "filename": session.original_filename,
        "duration_seconds": round(session.current_state.audio.shape[-1] / session.sample_rate, 3),
        "bpm": session.current_state.grid.tempo,
        "tempo": session.current_state.grid.tempo,
        "can_undo": session.can_undo,
        "can_redo": session.can_redo,
        "audio_url": f"/api/v1/chat/audio/{session_id}",
        "grid": session.current_state.grid,
    }


@router.get(
    "/audio/{session_id}",
    summary="Stream or download the current edited audio WAV file",
)
def get_audio_file(session_id: str):
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    path = settings.outputs_dir / f"edited_{session_id}.wav"
    if not path.exists():
        path = session.export_audio()
    return FileResponse(
        path=path,
        media_type="audio/wav",
        filename=f"edited_{session.original_filename}",
    )
