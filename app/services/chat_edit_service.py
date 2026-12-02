from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from app.analysis.audio_loader import load_audio
from app.analysis.edl.grid_transformer import (
    resolve_musical_bounds,
    transform_grid_insert,
    transform_grid_keep_only,
    transform_grid_remove,
    transform_grid_repeat,
)
from app.analysis.edl.interpreter import (
    generate_echo_statement,
    parse_natural_language_command,
)
from app.analysis.edl.session_manager import EditSession, session_manager
from app.analysis.edl.splice_engine import (
    apply_fade_audio,
    apply_gain_audio,
    insert_range_audio,
    keep_only_range_audio,
    remove_range_audio,
    repeat_range_audio,
)
from app.services.audio_service import analyze_audio_file
from app.schemas.beat_grid import BeatGrid
from app.schemas.edl import (
    ChatEditResponse,
    EchoStatement,
    FadeOp,
    GainOp,
    InsertRangeOp,
    KeepOnlyRangeOp,
    RemoveRangeOp,
    RepeatRangeOp,
    SessionInitResponse,
    TypedEditOperation,
)


def apply_operation_to_audio_and_grid(
    audio: np.ndarray,
    sample_rate: int,
    grid: BeatGrid,
    op: TypedEditOperation,
) -> Tuple[np.ndarray, BeatGrid, EchoStatement]:
    echo = generate_echo_statement(op, grid)

    if isinstance(op, RemoveRangeOp):
        s_sec, e_sec, _, _, _, _ = resolve_musical_bounds(
            grid,
            start_beat=op.start_beat,
            end_beat=op.end_beat,
            start_bar=op.start_bar,
            end_bar=op.end_bar,
        )
        new_audio = remove_range_audio(audio, sample_rate, s_sec, e_sec)
        new_dur = new_audio.shape[-1] / sample_rate
        new_grid = transform_grid_remove(grid, s_sec, e_sec, new_dur)
        return new_audio, new_grid, echo

    elif isinstance(op, KeepOnlyRangeOp):
        s_sec, e_sec, _, _, _, _ = resolve_musical_bounds(
            grid,
            start_beat=op.start_beat,
            end_beat=op.end_beat,
            start_bar=op.start_bar,
            end_bar=op.end_bar,
        )
        new_audio = keep_only_range_audio(audio, sample_rate, s_sec, e_sec)
        new_dur = new_audio.shape[-1] / sample_rate
        new_grid = transform_grid_keep_only(grid, s_sec, e_sec, new_dur)
        return new_audio, new_grid, echo

    elif isinstance(op, RepeatRangeOp):
        s_sec, e_sec, _, _, _, _ = resolve_musical_bounds(
            grid,
            start_beat=op.start_beat,
            end_beat=op.end_beat,
            start_bar=op.start_bar,
            end_bar=op.end_bar,
        )
        new_audio = repeat_range_audio(audio, sample_rate, s_sec, e_sec, times=op.times)
        new_dur = new_audio.shape[-1] / sample_rate
        new_grid = transform_grid_repeat(grid, s_sec, e_sec, op.times, new_dur)
        return new_audio, new_grid, echo

    elif isinstance(op, InsertRangeOp):
        s_sec, e_sec, _, _, _, _ = resolve_musical_bounds(
            grid,
            start_beat=op.source_start_beat,
            end_beat=op.source_end_beat,
            start_bar=op.source_start_bar,
            end_bar=op.source_end_bar,
        )
        t_sec, _, _, _, _, _ = resolve_musical_bounds(
            grid,
            start_beat=op.target_beat,
            start_bar=op.target_bar,
        )
        new_audio = insert_range_audio(audio, sample_rate, s_sec, e_sec, t_sec)
        new_dur = new_audio.shape[-1] / sample_rate
        new_grid = transform_grid_insert(grid, s_sec, e_sec, t_sec, new_dur)
        return new_audio, new_grid, echo

    elif isinstance(op, FadeOp):
        s_sec, e_sec, _, _, _, _ = resolve_musical_bounds(
            grid,
            start_beat=op.start_beat,
            end_beat=op.end_beat,
            start_bar=op.start_bar,
            end_bar=op.end_bar,
        )
        new_audio = apply_fade_audio(audio, sample_rate, s_sec, e_sec, fade_type=op.fade_type)
        return new_audio, grid, echo

    elif isinstance(op, GainOp):
        s_sec, e_sec, _, _, _, _ = resolve_musical_bounds(
            grid,
            start_beat=op.start_beat,
            end_beat=op.end_beat,
            start_bar=op.start_bar,
            end_bar=op.end_bar,
        )
        new_audio = apply_gain_audio(audio, sample_rate, s_sec, e_sec, gain_db=op.gain_db)
        return new_audio, grid, echo

    raise ValueError(f"Unsupported operation: {op}")


def init_chat_session(
    audio_path: Path,
    tracker_name: Optional[str] = None,
) -> SessionInitResponse:
    analysis = analyze_audio_file(
        file_path=audio_path,
        export_click_track=False,
        tracker_name=tracker_name,
    )
    bg_val = analysis["beat_grid"]
    grid = bg_val if isinstance(bg_val, BeatGrid) else BeatGrid(**bg_val)
    loaded = load_audio(audio_path)

    session = session_manager.create_session(
        initial_audio=loaded.original,
        initial_grid=grid,
        sample_rate=loaded.metadata.sample_rate,
        channels=loaded.metadata.num_channels,
        original_filename=audio_path.name,
        subtype="PCM_16" if not loaded.metadata.bit_depth else f"PCM_{loaded.metadata.bit_depth}",
    )

    exported_path = session.export_audio()
    audio_url = f"/api/v1/chat/audio/{session.session_id}"

    return SessionInitResponse(
        session_id=session.session_id,
        filename=audio_path.name,
        duration_seconds=float(grid.duration),
        sample_rate=loaded.metadata.sample_rate,
        channels=loaded.metadata.num_channels,
        bpm=grid.tempo,
        tempo=grid.tempo,
        grid=grid,
        audio_url=audio_url,
    )


def execute_chat_message(
    session_id: str,
    message: str,
) -> ChatEditResponse:
    session = session_manager.get_session(session_id)
    if not session:
        return ChatEditResponse(
            session_id=session_id,
            applied=False,
            message=f"Session '{session_id}' not found. Please upload or initialize a track first.",
            pushed_back=True,
            pushback_reason="Session not found",
        )

    current_grid = session.current_state.grid
    current_audio = session.current_state.audio
    sr = session.sample_rate

    op, pushback_reason, special_cmd = parse_natural_language_command(message, current_grid)

    if special_cmd == "UNDO":
        if not session.can_undo:
            return ChatEditResponse(
                session_id=session_id,
                applied=False,
                message="Nothing to undo. At the earliest edit state.",
                can_undo=False,
                can_redo=session.can_redo,
                duration_seconds=round(current_audio.shape[-1] / sr, 3),
                audio_url=f"/api/v1/chat/audio/{session_id}",
                grid=current_grid,
            )
        last_echo = session.undo()
        session.export_audio()
        new_state = session.current_state
        return ChatEditResponse(
            session_id=session_id,
            applied=True,
            echo=last_echo,
            message="Undid previous edit.",
            can_undo=session.can_undo,
            can_redo=session.can_redo,
            duration_seconds=round(new_state.audio.shape[-1] / sr, 3),
            audio_url=f"/api/v1/chat/audio/{session_id}",
            grid=new_state.grid,
        )

    if special_cmd == "REDO":
        if not session.can_redo:
            return ChatEditResponse(
                session_id=session_id,
                applied=False,
                message="Nothing to redo. At the latest edit state.",
                can_undo=session.can_undo,
                can_redo=False,
                duration_seconds=round(current_audio.shape[-1] / sr, 3),
                audio_url=f"/api/v1/chat/audio/{session_id}",
                grid=current_grid,
            )
        last_echo = session.redo()
        session.export_audio()
        new_state = session.current_state
        return ChatEditResponse(
            session_id=session_id,
            applied=True,
            echo=last_echo,
            message="Redid previously undone edit.",
            can_undo=session.can_undo,
            can_redo=session.can_redo,
            duration_seconds=round(new_state.audio.shape[-1] / sr, 3),
            audio_url=f"/api/v1/chat/audio/{session_id}",
            grid=new_state.grid,
        )

    if pushback_reason:
        return ChatEditResponse(
            session_id=session_id,
            applied=False,
            message=pushback_reason,
            pushed_back=True,
            pushback_reason=pushback_reason,
            can_undo=session.can_undo,
            can_redo=session.can_redo,
            duration_seconds=round(current_audio.shape[-1] / sr, 3),
            audio_url=f"/api/v1/chat/audio/{session_id}",
            grid=current_grid,
        )

    if not op:
        return ChatEditResponse(
            session_id=session_id,
            applied=False,
            message="No operation could be parsed from the message.",
            pushed_back=True,
            pushback_reason="Unrecognized command syntax",
            can_undo=session.can_undo,
            can_redo=session.can_redo,
            duration_seconds=round(current_audio.shape[-1] / sr, 3),
            audio_url=f"/api/v1/chat/audio/{session_id}",
            grid=current_grid,
        )

    new_audio, new_grid, echo = apply_operation_to_audio_and_grid(
        current_audio,
        sr,
        current_grid,
        op,
    )

    session.push_state(new_audio, new_grid, echo)
    session.export_audio()

    return ChatEditResponse(
        session_id=session_id,
        applied=True,
        echo=echo,
        message=echo.summary,
        can_undo=session.can_undo,
        can_redo=session.can_redo,
        duration_seconds=round(new_audio.shape[-1] / sr, 3),
        audio_url=f"/api/v1/chat/audio/{session_id}",
        grid=new_grid,
    )
