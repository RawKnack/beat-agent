from typing import Dict, List, Optional, Type

from app.analysis.trackers.base import BaseBeatTracker
from app.analysis.trackers.beat_this_tracker import BeatThisTracker
from app.analysis.trackers.librosa_tracker import LibrosaBaselineTracker
from app.config import settings

_REGISTRY: Dict[str, Type[BaseBeatTracker]] = {
    "beat_this": BeatThisTracker,
    "beatthis": BeatThisTracker,
    "librosa": LibrosaBaselineTracker,
    "librosa-baseline": LibrosaBaselineTracker,
}


def list_available_trackers() -> List[str]:
    return ["beat_this", "librosa"]


def get_tracker(name: Optional[str] = None) -> BaseBeatTracker:
    target_name = (name or settings.tracker_backend).strip().lower()
    tracker_class = _REGISTRY.get(target_name)
    if tracker_class is None:
        raise ValueError(
            f"Unknown tracker '{target_name}'. Available: {list_available_trackers()}"
        )
    return tracker_class()
