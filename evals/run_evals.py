#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.analysis.audio_loader import load_audio
from app.analysis.preprocessing import preprocess_for_analysis
from app.analysis.trackers.factory import get_tracker, list_available_trackers
from app.analysis.grid_builder import build_beat_grid


def parse_reference_file(ref_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    lines = ref_path.read_text(encoding="utf-8").strip().splitlines()
    beats: List[float] = []
    downbeats: List[float] = []

    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        timestamp = float(parts[0])
        beats.append(timestamp)
        if len(parts) > 1 and parts[1] == "1":
            downbeats.append(timestamp)

    return np.asarray(beats, dtype=np.float64), np.asarray(downbeats, dtype=np.float64)


def compute_metrics(
    reference: np.ndarray,
    estimated: np.ndarray,
    label: str = "beat",
) -> Dict[str, float]:
    import mir_eval

    results: Dict[str, float] = {}

    if len(reference) == 0 or len(estimated) == 0:
        for window_ms in (70, 20):
            results[f"{label}_f_{window_ms}ms"] = 0.0
        return results

    ref_sorted = np.sort(reference)
    est_sorted = np.sort(estimated)

    for window_ms in (70, 20):
        window_s = window_ms / 1000.0
        f = mir_eval.beat.f_measure(
            ref_sorted,
            est_sorted,
            f_measure_threshold=window_s,
        )
        results[f"{label}_f_{window_ms}ms"] = round(float(f), 4)

    return results


def run_single_tracker(
    audio_path: Path,
    tracker_name: str,
    reference_beats: Optional[np.ndarray] = None,
    reference_downbeats: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    loaded = load_audio(audio_path)
    preprocessed = preprocess_for_analysis(
        loaded.mono,
        loaded.metadata.sample_rate,
    )

    tracker = get_tracker(tracker_name)
    output = tracker.track(preprocessed.audio, preprocessed.sample_rate)

    beat_grid = build_beat_grid(
        track_id=audio_path.stem,
        duration=loaded.metadata.duration,
        bpm=output.bpm,
        beat_times=output.beat_times,
        confidence=output.confidence,
        downbeat_times=output.downbeat_times,
        tracker_name=output.tracker_name,
        tracker_version=output.tracker_version,
        detection_metadata=output.metadata,
    )

    summary: Dict[str, Any] = {
        "file": str(audio_path),
        "tracker": tracker_name,
        "tracker_version": output.tracker_version,
        "duration_s": round(loaded.metadata.duration, 3),
        "bpm_estimated": round(output.bpm, 2),
        "grid_type": beat_grid.grid_type.value,
        "beats_detected": len(output.beat_times),
        "downbeats_detected": len(beat_grid.downbeat_times),
        "confidence": round(output.confidence, 4),
    }

    if reference_beats is not None and len(reference_beats) > 0:
        beat_metrics = compute_metrics(reference_beats, output.beat_times, label="beat")
        summary["beat_metrics"] = beat_metrics
        summary["reference_beat_count"] = len(reference_beats)

        if reference_downbeats is not None and len(reference_downbeats) > 0:
            est_downbeats = np.asarray(beat_grid.downbeat_times, dtype=np.float64)
            downbeat_metrics = compute_metrics(
                reference_downbeats,
                est_downbeats,
                label="downbeat",
            )
            summary["downbeat_metrics"] = downbeat_metrics
            summary["reference_downbeat_count"] = len(reference_downbeats)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2 Beat Agent Evaluation and Benchmark Harness"
    )
    parser.add_argument("audio", type=Path, help="Audio file to analyze")
    parser.add_argument(
        "reference",
        type=Path,
        nargs="?",
        help="Optional reference annotation file (timestamps, optional beat number)",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="beat_this",
        choices=["beat_this", "librosa", "all"],
        help="Tracker to evaluate (default: beat_this)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare Librosa baseline and Beat This! side-by-side",
    )
    args = parser.parse_args()

    ref_beats, ref_downbeats = None, None
    if args.reference:
        ref_beats, ref_downbeats = parse_reference_file(args.reference)

    trackers_to_run = (
        ["librosa", "beat_this"]
        if (args.compare or args.tracker == "all")
        else [args.tracker]
    )

    results = []
    for tracker in trackers_to_run:
        res = run_single_tracker(
            audio_path=args.audio,
            tracker_name=tracker,
            reference_beats=ref_beats,
            reference_downbeats=ref_downbeats,
        )
        results.append(res)

    print(json.dumps(results if len(results) > 1 else results[0], indent=2))


if __name__ == "__main__":
    main()
