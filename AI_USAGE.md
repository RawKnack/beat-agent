# AI Usage

## Tools Used

- **Antigravity (Claude Sonnet 4.6 Thinking & Gemini 3.8 Flash)** — primary coding assistant.

## What Was Delegated

- Initial scaffolding of Phase 1, Phase 2, and Phase 3 modules, schemas, and routes.
- Draft implementations of `LibrosaBaselineTracker`, `BeatThisTracker`, and `compute_synchronization`.
- Test suite generation for variable tempo, genuine downbeat alignment, audio time stretching, and synchronization error metrics.

## What Was Reviewed Line by Line

- `app/analysis/sync/engine.py`: Calculation of applied stretch factor $r = \text{tempo}_A / \text{tempo}_B$, anchor downbeat offset $\tau = t_{A,\text{anchor}} - t_{B,\text{anchor}} / r$, nearest-beat correspondence windowing, and residual error computations.
- `app/analysis/sync/renderer.py`: Audio array zero-padding, length matching, and headroom-preserving peak normalization to avoid digital clipping.
- `app/services/sync_service.py`: Multi-track analysis orchestration, error propagation, and thread pool offloading via `run_in_executor`.
- `evals/run_sync_evals.py`: Metric calculation for MAE, median error, max error, and synthetic scenario evaluation.

## Cases Where the AI Was Wrong or Subtly Off

1. **Bit depth detection:** The first draft called `sf.SoundFile.subtype_info()` which does
   not exist in soundfile 0.14. Corrected to check the `subtype` string directly for bit-width
   substrings (`'16'`, `'24'`, `'32'`).

2. **BPM scalar extraction:** In librosa 1.x, `beat_track()` returns `(tempo, beat_frames)`
   where `tempo` can be a 0-D or 1-D numpy array depending on the code path. The AI's first
   draft did `float(bpm)` which raises on a 1-D array. Fixed to `float(np.atleast_1d(bpm)[0])`.

3. **FastAPI JSON Serialization of NumPy Scalar Types:** In `preprocessing.py` and `audio_service.py`,
   boolean expressions (`rms_db < SILENCE_THRESHOLD_DB`) evaluated to `np.bool_` instead of standard
   Python `bool`. FastAPI's `jsonable_encoder` failed with `TypeError: 'numpy.bool' object is not iterable`
   during the POST `/api/v1/audio/analyze` response serialization. Caught during live smoke testing
   and resolved by explicitly casting to `bool(...)` and `float(...)`.

4. **`mir_eval.beat.f_measure` Return Signature:** In `evals/run_evals.py`, the AI assumed
   `mir_eval.beat.f_measure` returned a 3-tuple `(f_measure, precision, recall)`. In reality,
   `mir_eval.beat.f_measure` returns a single `float` value (`f_measure`), causing a
   `TypeError: cannot unpack non-iterable float object`. Caught during Phase 2 test suite
   execution and corrected immediately.

5. **`Tuple` Type Annotation Missing in `run_sync_evals.py`:** When authoring `evals/run_sync_evals.py`,
   `Tuple` was referenced in function return type signatures without being imported from `typing`.
   Caught during evaluation harness test run and fixed immediately.

6. **BeatGrid Schema Unpacking in `init_chat_session`:** The initial draft assumed `analysis["beat_grid"]`
   returned a raw dict and attempted `BeatGrid(**analysis["beat_grid"])`. Because `analysis["beat_grid"]`
   was already a validated `BeatGrid` instance, Python raised `TypeError: argument after ** must be a mapping, not BeatGrid`.
   Caught during test execution and resolved by checking `isinstance(bg_val, BeatGrid)`.

7. **Terminal Punctuation in Chat Commands:** Benchmark Session 1 in the assignment specification specifies
   `Undo.` with a trailing period. The initial natural language parser matched exact string membership in
   `["undo", "undo edit"]`, failing on the period. Fixed by stripping terminal punctuation (`.rstrip(".!?,")`).

8. **Interval Boundary Semantics in Beat Grid Slicing:** `transform_grid_keep_only` initially used a closed
   interval `start_sec <= b.timestamp <= end_sec`. For a 4-beat bar from 2.0s to 4.0s, the beat at exactly 4.0s
   (the downbeat of the next bar) was included, yielding 5 beats instead of 4. Corrected to half-open interval
   `start_sec <= b.timestamp < end_sec` to match audio buffer chunking.

9. **Repeated Unit Words in Range Expressions:** The command `Cut beat 80 to beat 96` repeated the word `beat`
   before the second index. The initial regex expected `cut beats? (\d+) to (\d+)`, which failed to parse.
   Updated to `r"(?:remove|delete|cut|chop)\s*beats?\s*(\d+)\s*(?:-|to)\s*(?:beats?\s*)?(\d+)"` to handle
   natural variations.
