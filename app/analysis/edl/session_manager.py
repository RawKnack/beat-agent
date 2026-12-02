import json
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf

from app.config import settings
from app.schemas.beat_grid import BeatGrid
from app.schemas.edl import EchoStatement


@dataclass
class SessionState:
    audio: np.ndarray
    grid: BeatGrid
    echo: Optional[EchoStatement] = None


class EditSession:
    def __init__(
        self,
        session_id: str,
        initial_audio: np.ndarray,
        initial_grid: BeatGrid,
        sample_rate: int,
        channels: int,
        original_filename: str,
        subtype: Optional[str] = "PCM_16",
    ) -> None:
        self.session_id = session_id
        self.sample_rate = sample_rate
        self.channels = channels
        self.original_filename = original_filename
        self.subtype = subtype or "PCM_16"
        self.current_state = SessionState(audio=initial_audio.copy(), grid=initial_grid)
        self.undo_stack: List[SessionState] = []
        self.redo_stack: List[SessionState] = []
        self._persist_session()

    def _get_session_dir(self) -> Path:
        s_dir = settings.data_dir / "sessions" / self.session_id
        s_dir.mkdir(parents=True, exist_ok=True)
        return s_dir

    def _persist_session(self) -> None:
        s_dir = self._get_session_dir()
        meta = {
            "session_id": self.session_id,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "original_filename": self.original_filename,
            "subtype": self.subtype,
            "grid": self.current_state.grid.model_dump(),
        }
        with (s_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        audio = self.current_state.audio
        write_data = audio.T if audio.ndim > 1 else audio
        sf.write(str(s_dir / "current_audio.wav"), write_data, self.sample_rate)

    def push_state(
        self,
        new_audio: np.ndarray,
        new_grid: BeatGrid,
        echo: EchoStatement,
    ) -> None:
        self.undo_stack.append(self.current_state)
        self.current_state = SessionState(audio=new_audio.copy(), grid=new_grid, echo=echo)
        self.redo_stack.clear()
        self._persist_session()

    def undo(self) -> Optional[EchoStatement]:
        if not self.undo_stack:
            return None
        self.redo_stack.append(self.current_state)
        self.current_state = self.undo_stack.pop()
        self._persist_session()
        return self.current_state.echo

    def redo(self) -> Optional[EchoStatement]:
        if not self.redo_stack:
            return None
        self.undo_stack.append(self.current_state)
        self.current_state = self.redo_stack.pop()
        self._persist_session()
        return self.current_state.echo

    @property
    def can_undo(self) -> bool:
        return len(self.undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self.redo_stack) > 0

    def export_audio(self, output_dir: Optional[Path] = None) -> Path:
        out_root = output_dir or settings.outputs_dir
        out_root.mkdir(parents=True, exist_ok=True)
        filename = f"edited_{self.session_id}.wav"
        target_path = out_root / filename

        audio = self.current_state.audio
        write_data = audio.T if audio.ndim > 1 else audio

        valid_subtype = self.subtype if self.subtype in ["PCM_16", "PCM_24", "PCM_32", "FLOAT"] else "PCM_16"
        sf.write(str(target_path), write_data, self.sample_rate, subtype=valid_subtype)
        return target_path


class SessionManager:
    def __init__(self) -> None:
        self._sessions: Dict[str, EditSession] = {}

    def create_session(
        self,
        initial_audio: np.ndarray,
        initial_grid: BeatGrid,
        sample_rate: int,
        channels: int,
        original_filename: str,
        subtype: Optional[str] = "PCM_16",
        session_id: Optional[str] = None,
    ) -> EditSession:
        sid = session_id or str(uuid.uuid4())
        session = EditSession(
            session_id=sid,
            initial_audio=initial_audio,
            initial_grid=initial_grid,
            sample_rate=sample_rate,
            channels=channels,
            original_filename=original_filename,
            subtype=subtype,
        )
        self._sessions[sid] = session
        return session

    def get_session(self, session_id: str) -> Optional[EditSession]:
        if session_id in self._sessions:
            return self._sessions[session_id]

        s_dir = settings.data_dir / "sessions" / session_id
        meta_file = s_dir / "meta.json"
        audio_file = s_dir / "current_audio.wav"

        if meta_file.exists() and audio_file.exists():
            try:
                with meta_file.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
                audio_data, sr = sf.read(str(audio_file), always_2d=False)
                audio_arr = audio_data.T if audio_data.ndim > 1 else audio_data

                grid = BeatGrid(**meta["grid"])
                session = EditSession(
                    session_id=session_id,
                    initial_audio=audio_arr.astype(np.float32),
                    initial_grid=grid,
                    sample_rate=int(meta["sample_rate"]),
                    channels=int(meta["channels"]),
                    original_filename=meta["original_filename"],
                    subtype=meta.get("subtype", "PCM_16"),
                )
                self._sessions[session_id] = session
                return session
            except Exception:
                return None

        return None

    def delete_session(self, session_id: str) -> bool:
        if session_id in self._sessions:
            del self._sessions[session_id]
        s_dir = settings.data_dir / "sessions" / session_id
        if s_dir.exists():
            shutil.rmtree(s_dir, ignore_errors=True)
            return True
        return False


session_manager = SessionManager()
