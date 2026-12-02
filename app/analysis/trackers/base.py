from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np


@dataclass
class TrackerOutput:
    bpm: float
    beat_times: np.ndarray
    downbeat_times: np.ndarray
    confidence: float
    tracker_name: str
    tracker_version: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseBeatTracker(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def version(self) -> str:
        pass

    @abstractmethod
    def track(self, audio: np.ndarray, sample_rate: int) -> TrackerOutput:
        pass
