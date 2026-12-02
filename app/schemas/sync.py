from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SyncStatus(str, Enum):
    SYNCHRONIZED = "synchronized"
    SYNCHRONIZATION_POSSIBLE = "synchronization_possible"
    LOW_CONFIDENCE = "low_confidence"
    INCOMPATIBLE_RHYTHM = "incompatible_rhythm"
    INSUFFICIENT_DATA = "insufficient_data"


class BeatCorrespondence(BaseModel):
    beat_index_a: int = Field(..., ge=1, description="One-based index of beat on Track A.")
    beat_time_a: float = Field(..., ge=0.0, description="Timestamp of Track A beat in seconds.")
    beat_index_b: int = Field(..., ge=1, description="One-based index of beat on Track B.")
    aligned_beat_time_b: float = Field(..., ge=0.0, description="Timestamp of Track B beat after alignment.")
    alignment_error_ms: float = Field(..., ge=0.0, description="Absolute difference in milliseconds between aligned beats.")


class DownbeatAlignmentInfo(BaseModel):
    target_downbeat_time_a: float = Field(..., ge=0.0, description="Anchor downbeat timestamp on Track A in seconds.")
    aligned_downbeat_time_b: float = Field(..., ge=0.0, description="Track B anchor downbeat timestamp after transformation.")
    downbeat_offset_ms: float = Field(..., description="Signed offset in milliseconds between downbeats.")
    anchor_bar_a: int = Field(..., ge=0, description="Bar number on Track A chosen as sync anchor.")
    anchor_bar_b: int = Field(..., ge=0, description="Bar number on Track B chosen as sync anchor.")


class SyncMetrics(BaseModel):
    mean_absolute_error_ms: float = Field(..., ge=0.0, description="Mean absolute alignment error across matched beats.")
    median_error_ms: float = Field(..., ge=0.0, description="Median alignment error across matched beats.")
    max_error_ms: float = Field(..., ge=0.0, description="Maximum alignment error across matched beats.")
    downbeat_error_ms: Optional[float] = Field(None, ge=0.0, description="Absolute error between anchor downbeats in ms.")
    residual_offset_ms: float = Field(..., description="Overall residual offset between beat tracks in ms.")
    tempo_mismatch_bpm: float = Field(..., ge=0.0, description="Absolute residual tempo mismatch in BPM after scaling.")


class SyncResult(BaseModel):
    track_a_id: str = Field(..., description="Identifier of reference master Track A.")
    track_b_id: str = Field(..., description="Identifier of slave Track B to align.")
    tempo_a: float = Field(..., ge=0.0, description="Estimated BPM of Track A.")
    tempo_b: float = Field(..., ge=0.0, description="Estimated BPM of Track B.")
    estimated_initial_offset_seconds: float = Field(..., description="Initial raw time difference between beat onsets.")
    tempo_ratio: float = Field(..., gt=0.0, description="Theoretical tempo ratio tempo_a / tempo_b.")
    applied_stretch_ratio: float = Field(..., gt=0.0, description="Applied time-stretch factor on Track B.")
    applied_offset_seconds: float = Field(..., description="Time shift in seconds applied to Track B.")
    beat_correspondences: List[BeatCorrespondence] = Field(
        default_factory=list,
        description="Matched beat pairs between Track A and aligned Track B.",
    )
    downbeat_alignment: Optional[DownbeatAlignmentInfo] = Field(
        None,
        description="Downbeat alignment details when downbeats are detected.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Overall synchronization confidence score in range [0, 1].",
    )
    status: SyncStatus = Field(..., description="Qualitative synchronization classification status.")
    metrics: SyncMetrics = Field(..., description="Quantitative alignment error metrics.")
    preview_audio_path: Optional[str] = Field(
        None,
        description="Path to rendered two-track overlap audio preview.",
    )
    preview_audio_url: Optional[str] = Field(
        None,
        description="HTTP URL to stream or download the rendered two-track mix.",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Diagnostic details, track lengths, and stretch parameters.",
    )
