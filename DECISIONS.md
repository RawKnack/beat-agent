# Engineering Decisions

## Phase 1 Decisions

| # | Decision | Options considered | Choice | Trade-off | What would change this |
|---|---|---|---|---|---|
| 1 | Beat tracker for Phase 1 | Librosa, Beat This!, madmom, BeatNet | Librosa | Easiest to install and run on Windows CPU; well-understood failure modes. Known to miss the ±20 ms target. | Move to Beat This! in Phase 2 for production accuracy. |
| 2 | Downbeat detection in Phase 1 | Neural model (madmom DBN), infer from grid | Infer from time signature | No neural downbeat detector was production-ready on Windows without C++ build tools in Phase 1. Inference is explicit and documented as a limitation. | Phase 2: add madmom RNNDownBeatProcessor or Beat This! downbeat output. |
| 3 | Confidence metric | Calibrated probability (requires labelled data), ratio-based heuristic | Ratio of beat-position onset strength to global mean | No calibration data available; heuristic is interpretable and honest. | Calibrate against mir_eval F-measure on a test set. |
| 4 | Grid type | Constant BPM, variable BPM | Constant | Librosa's beat_track assumes constant tempo. Labelling it CONSTANT makes the assumption explicit. | Phase 2: use variable-tempo grid calculation. |
| 5 | Indexing convention | Zero-based, one-based | One-based for both beat_index and bar_number | Matches how musicians count bars and beats; aligns with how the PDF describes edits (e.g. "cut beat 33 to 64"). | No reason to change. |
| 6 | Click track frequency | 1 kHz beat / 1.5 kHz downbeat, single pitch | 1 kHz / 1.5 kHz | Standard click track frequencies; clearly audible without masking programme material. | Lower frequencies if masking is a problem on bass-heavy material. |
| 7 | Async FastAPI | Blocking sync route, run_in_executor | run_in_executor | Audio analysis blocks the event loop for 3–15 s. run_in_executor moves it to a thread pool without requiring Celery. | Add a task queue in Phase 4 if concurrent editing sessions overload worker threads. |
| 8 | File storage during analysis | Keep upload on disk after analysis, delete immediately | Delete upload immediately after analysis | Avoids accumulating large binary files in data/uploads/ between requests. | Persist if the API needs to serve the original file back. |
| 9 | Virtual environment | Global install, project venv | Project venv at beat-agent/venv/ | Isolates dependencies from other projects in the same Python installation. | No reason to change. |
| 10 | MP3 decoding | audioread (librosa default), pydub + ffmpeg, soundfile | librosa.load (uses soundfile + audioread fallback) | Zero extra dependencies; soundfile handles WAV/FLAC natively, audioread handles MP3 via system codecs. | Add pydub + ffmpeg explicitly if audioread fails on a target platform. |

## Phase 2 Decisions

| # | Decision | Options considered | Choice | Trade-off | What would change this |
|---|---|---|---|---|---|
| 11 | Advanced Tracker Selection | Beat This!, madmom, BeatNet | Beat This! (`final0` model) | `madmom` has no Python 3.12 binary wheels and fails C++ compilation on Windows; `BeatNet` depends directly on `madmom`. `Beat This!` runs natively in PyTorch on CPU, requires zero C compilation, and jointly predicts beats and downbeats. | If `madmom` releases Python 3.12+ binary wheels. |
| 12 | Tracker Architecture | Hardcoded single model, modular factory pattern | `BaseBeatTracker` ABC + Registry Factory | Clean abstraction allowing runtime selection via config or query parameter (`?tracker=beat_this` vs `?tracker=librosa`). Baseline is preserved. | No reason to change. |
| 13 | Variable Tempo Representation | Global BPM only, step intervals, piecewise curves | `LocalTempoPoint` per beat interval ($BPM_i = 60 / \Delta t_i$) + global summary | Preserves local fluctuations without forcing uniform spacing. Includes standard deviation threshold (3.5 BPM) to distinguish human micro-timing from macro tempo changes. | Add explicit spline interpolation if sub-beat time stretching requires continuous curves in future phases. |
| 14 | Genuine Downbeat Alignment | Pure heuristic, neural joint output | Dual-head output from `Beat This!` matched to nearest beat timestamp within 70 ms | Downbeats reflect genuine acoustic downbeat predictions; pickups (beats before first downbeat) are assigned bar 0. Unknown downbeats are never fabricated. | If future multi-genre tracks require meter-specific DBN post-processors. |
| 15 | Backwards Compatibility | Breaking schema redesign, additive non-breaking extension | Additive non-breaking schema extension | Existing Phase 1 consumers receive identical root fields (`track_id`, `duration`, `tempo`, `beats`, `downbeat_times`), while Phase 2 consumers access `local_tempos`, `tracker_version`, and `detection_metadata`. | If API undergoes major v2 redesign. |

## Phase 3 Decisions

| # | Decision | Options considered | Choice | Trade-off | What would change this |
|---|---|---|---|---|---|
| 16 | Pitch-Preserved Time-Stretching | Rubber Band CLI / pyrubberband, soxr resampler, Librosa Phase Vocoder | `librosa.effects.time_stretch` (Phase Vocoder) | Rubber Band requires compiling external C++ binaries and modifying Windows system PATH. Librosa Phase Vocoder runs 100% within the Python environment with zero external binary dependencies while strictly preserving pitch. | If Rubber Band provides pre-built wheels with bundled static DLLs for Windows Python 3.12. |
| 17 | Downbeat Anchor Alignment | Naive onset-offset, downbeat-to-downbeat projection | Target anchor bar alignment: $\tau = t_{A,\text{anchor}} - t_{B,\text{anchor}} / r$ | Matches bar boundaries directly so kick onsets and musical downbeats overlap precisely (as required by DJ mixing). Falls back to beat 1 if downbeats are absent. | If multi-meter phase tracking is required across variable meter changes. |
| 18 | Sync Preview Summing & Headroom | Hard sum with clipping, dynamic compression, peak-normalized sum | Equal-weight sum ($0.5 A + 0.5 B$) scaled to -0.5 dBFS ($0.95$ peak) | Prevents digital clipping/wrap-around distortion when two hot signals overlap, maintaining transparent preview quality. | If automated DJ ducking/crossfading curves are requested. |
| 19 | Sync Status Qualification | Single binary boolean, multi-tier status enum | 5-state enum (`synchronized`, `synchronization_possible`, `low_confidence`, `incompatible_rhythm`, `insufficient_data`) | Transparently communicates alignment quality to callers instead of masking large timing errors behind a boolean success flag. | If caller requires strict binary pass/fail thresholds. |

## Phase 4 Decisions

| # | Decision | Options considered | Choice | Trade-off | What would change this |
|---|---|---|---|---|---|
| 20 | Zero-Click Audio Splicing | Hard array concatenation, nearest zero-crossing search only, micro-crossfading | Zero-crossing search combined with 5–10 ms equal-power micro-crossfades ($\cos / \sin$ ramps) | Small (~5 ms) temporal transition around cut points, but eliminates sharp step discontinuities and digital clicks completely. | If microsecond-level sample-exact un-blended cuts are explicitly requested for scientific pulse analysis. |
| 21 | Beat Grid Preservation Post-Edit | Re-running neural tracker on spliced audio, deterministic mathematical grid transformation | Deterministic transformation (`grid_transformer.py`) with re-indexing | Sub-millisecond execution with mathematically exact alignment to cut points; avoids neural tracker hallucination on short audio fragments. | If an edit changes global tempo or adds swing requiring full re-estimation. |
| 22 | Natural Language Interpretation & Pushback | Raw prompt LLM generation, regex parser, hybrid interpreter | Deterministic rule parser with explicit pushback for subjective requests | Zero API key requirement, zero token spend, 100% reproducible headless evals; immediately pushes back on ambiguous subjective requests ("Chop out the boring part") as required by the assignment. | If open-ended non-musical conversational commands are supported. |
| 23 | Undo / Redo State Architecture | Re-executing EDL from origin, snapshot stack | In-memory `SessionState(audio, grid, echo)` stack per session | Uses memory for audio arrays, but provides instant zero-latency undo/redo without re-computing past splices. | Move to disk-backed swap or diff-based EDL playback if sessions exceed 100+ turns on memory-constrained servers. |
| 24 | Interactive Frontend Preview Player | External React/Next.js SPA, CLI chat only, native single-page HTML5 Canvas + Web Audio API | Single-page HTML5 Canvas + Web Audio player served directly at `GET /` | Zero node/npm build dependencies; instant preview of waveform, bar numbers, beat grid lines, and interactive chat. | If a full multi-track DAW timeline with drag-and-drop clips is needed in future products. |
