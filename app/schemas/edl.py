from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field

from app.schemas.beat_grid import BeatGrid


class EditOpType(str, Enum):
    REMOVE_RANGE = "remove_range"
    KEEP_ONLY_RANGE = "keep_only_range"
    REPEAT_RANGE = "repeat_range"
    INSERT_RANGE = "insert_range"
    FADE = "fade"
    GAIN = "gain"


class BaseEditOperation(BaseModel):
    op_type: EditOpType


class RemoveRangeOp(BaseEditOperation):
    op_type: Literal[EditOpType.REMOVE_RANGE] = EditOpType.REMOVE_RANGE
    start_beat: Optional[int] = Field(None, ge=1)
    end_beat: Optional[int] = Field(None, ge=1)
    start_bar: Optional[int] = Field(None, ge=0)
    end_bar: Optional[int] = Field(None, ge=0)


class KeepOnlyRangeOp(BaseEditOperation):
    op_type: Literal[EditOpType.KEEP_ONLY_RANGE] = EditOpType.KEEP_ONLY_RANGE
    start_beat: Optional[int] = Field(None, ge=1)
    end_beat: Optional[int] = Field(None, ge=1)
    start_bar: Optional[int] = Field(None, ge=0)
    end_bar: Optional[int] = Field(None, ge=0)


class RepeatRangeOp(BaseEditOperation):
    op_type: Literal[EditOpType.REPEAT_RANGE] = EditOpType.REPEAT_RANGE
    start_beat: Optional[int] = Field(None, ge=1)
    end_beat: Optional[int] = Field(None, ge=1)
    start_bar: Optional[int] = Field(None, ge=0)
    end_bar: Optional[int] = Field(None, ge=0)
    times: int = Field(1, ge=1)


class InsertRangeOp(BaseEditOperation):
    op_type: Literal[EditOpType.INSERT_RANGE] = EditOpType.INSERT_RANGE
    source_start_beat: Optional[int] = Field(None, ge=1)
    source_end_beat: Optional[int] = Field(None, ge=1)
    source_start_bar: Optional[int] = Field(None, ge=0)
    source_end_bar: Optional[int] = Field(None, ge=0)
    target_beat: Optional[int] = Field(None, ge=1)
    target_bar: Optional[int] = Field(None, ge=0)


class FadeOp(BaseEditOperation):
    op_type: Literal[EditOpType.FADE] = EditOpType.FADE
    start_beat: Optional[int] = Field(None, ge=1)
    end_beat: Optional[int] = Field(None, ge=1)
    start_bar: Optional[int] = Field(None, ge=0)
    end_bar: Optional[int] = Field(None, ge=0)
    fade_type: Literal["in", "out"] = "out"


class GainOp(BaseEditOperation):
    op_type: Literal[EditOpType.GAIN] = EditOpType.GAIN
    start_beat: Optional[int] = Field(None, ge=1)
    end_beat: Optional[int] = Field(None, ge=1)
    start_bar: Optional[int] = Field(None, ge=0)
    end_bar: Optional[int] = Field(None, ge=0)
    gain_db: float = 0.0


TypedEditOperation = Annotated[
    Union[
        RemoveRangeOp,
        KeepOnlyRangeOp,
        RepeatRangeOp,
        InsertRangeOp,
        FadeOp,
        GainOp,
    ],
    Field(discriminator="op_type"),
]


class EchoStatement(BaseModel):
    action: str
    target_description: str
    start_beat: Optional[int] = None
    end_beat: Optional[int] = None
    start_bar: Optional[int] = None
    end_bar: Optional[int] = None
    start_time_seconds: float
    end_time_seconds: float
    duration_seconds: float
    summary: str


class ChatEditRequest(BaseModel):
    session_id: str
    message: str


class ChatEditResponse(BaseModel):
    session_id: str
    applied: bool
    echo: Optional[EchoStatement] = None
    message: str
    pushed_back: bool = False
    pushback_reason: Optional[str] = None
    can_undo: bool = False
    can_redo: bool = False
    duration_seconds: float = 0.0
    audio_url: Optional[str] = None
    grid: Optional[BeatGrid] = None


class SessionInitResponse(BaseModel):
    session_id: str
    filename: str
    duration_seconds: float
    sample_rate: int
    channels: int
    bpm: float
    tempo: Optional[float] = None
    grid: BeatGrid
    audio_url: str
