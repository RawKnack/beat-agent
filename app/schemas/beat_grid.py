from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class GridType(str, Enum):
    CONSTANT = "constant"
    VARIABLE = "variable"


class TimeSignature(BaseModel):
    numerator: int = Field(..., ge=1, le=32, description="Beats per bar")
    denominator: int = Field(..., ge=1, le=32, description="Note value of one beat")

    def __str__(self) -> str:
        return f"{self.numerator}/{self.denominator}"


class LocalTempoPoint(BaseModel):
    beat_index: int = Field(..., ge=1, description="One-based index of the beat starting this interval.")
    timestamp: float = Field(..., ge=0.0, description="Timestamp in seconds.")
    interval_seconds: float = Field(..., gt=0.0, description="Duration in seconds to the next beat.")
    local_bpm: float = Field(..., gt=0.0, description="Instantaneous BPM calculated as 60 / interval.")


class Beat(BaseModel):
    beat_index: int = Field(
        ...,
        ge=1,
        description="One-based position of this beat from the start of the track.",
    )
    timestamp: float = Field(
        ...,
        ge=0.0,
        description="Beat onset position in seconds from the start of the track.",
    )
    bar_number: Optional[int] = Field(
        None,
        ge=0,
        description="One-based bar number this beat belongs to, or 0 for pickup bar.",
    )
    position_in_bar: Optional[int] = Field(
        None,
        ge=1,
        description="One-based position of this beat within its bar.",
    )
    is_downbeat: bool = Field(
        False,
        description="True if this beat was identified as a downbeat (bar onset).",
    )
    local_bpm: Optional[float] = Field(
        None,
        gt=0.0,
        description="Local BPM leading into the next beat.",
    )


class BeatGrid(BaseModel):
    track_id: str = Field(..., description="Unique identifier for the analysed track.")
    duration: float = Field(..., ge=0.0, description="Total track duration in seconds.")
    tempo: float = Field(..., ge=0.0, description="Estimated global BPM.")
    time_signature: Optional[TimeSignature] = Field(
        None,
        description="Detected or assumed time signature, or None when unknown.",
    )
    beats: List[Beat] = Field(
        default_factory=list,
        description="All detected beats in chronological order.",
    )
    downbeat_times: List[float] = Field(
        default_factory=list,
        description="Timestamps in seconds of detected downbeats.",
    )
    confidence: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Tracker confidence score in range [0, 1].",
    )
    downbeat_confidence: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Downbeat detection confidence if available.",
    )
    grid_type: GridType = Field(
        GridType.CONSTANT,
        description="CONSTANT for steady tempo tracks, VARIABLE for tempo-changing music.",
    )
    beat_index_convention: str = Field(
        "one-based",
        description="beat_index starts at 1 for the first detected beat.",
    )
    bar_number_convention: str = Field(
        "one-based",
        description="bar_number starts at 1 for the first detected bar.",
    )
    tracker: str = Field(
        "beat_this",
        description="Identifier of the beat-tracking algorithm used.",
    )
    tracker_version: str = Field(
        "1.1.0",
        description="Version string of the beat-tracking algorithm.",
    )
    local_tempos: List[LocalTempoPoint] = Field(
        default_factory=list,
        description="Instantaneous local tempo measurements across consecutive beat pairs.",
    )
    detection_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Tracker-specific diagnostics and execution metadata.",
    )
