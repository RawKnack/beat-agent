# Beat Agent

A modular audio AI service and interactive web application that analyzes audio tracks (`WAV`, `MP3`, `FLAC`), detects beats, local tempos, and genuine downbeats using neural (`Beat This!`) or baseline (`librosa`) trackers, beat-matches and merges two tracks with pitch-preserved time-stretching, and provides a conversational beat-grid audio editor with zero-click splicing and undo/redo state management.

---

## System Architecture

Beat Agent follows a **strict separation between intent interpretation and deterministic signal processing**: natural language (via LLM tool calling or deterministic rule parsing) only emits typed musical edit operations in **beats and bars**, while DSP engines resolve exact sample boundaries, snap to zero-crossings, apply micro-crossfades, and transform the beat grid mathematically.

### Architecture Block Diagram

![Beat Agent High-Level Architecture](architecture_flowchart.png)

```text
                +----------------------------------------------------------+
                |                 Frontend Web UI (Browser)                |
                |  Upload Audio | Waveform & Beat Grid | Chat | Track Sync |
                +-----------------------------+----------------------------+
                                              | HTTP / REST
                                              v
                +----------------------------------------------------------+
                |        FastAPI Backend (API & Session Orchestration)     |
                |   Validates Uploads | Routes Requests | Undo/Redo State  |
                +--------------+--------------+--------------+-------------+
                               |              |              |
              +----------------+              |              +----------------+
              v                               v                               v
+---------------------------+   +---------------------------+   +---------------------------+
|       Beat Analyzer       |   |    Chat Editing Agent     |   |      Two-Track Sync       |
|  Detects BPM, Beats &     |   |  AI / Rule Parser +       |   |  Tempo Stretch & Downbeat |
|  Downbeats                |   |  Beat-Accurate Splicing   |   |  Alignment to Merge Audio |
+-------------+-------------+   +-------------+-------------+   +-------------+-------------+
              |                               |                               |
              +----------------+              |              +----------------+
                               v              v              v
                +----------------------------------------------------------+
                |                    Outputs & Playback                    |
                |   Edited Audio (WAV) | Beat Grid (JSON) | Merged Mix     |
                +----------------------------------------------------------+
```

### Architectural Layers

| Layer | Responsibility | Key Modules |
|---|---|---|
| **Presentation (`app/static/`)** | Single-page HTML5 Canvas waveform visualizer, Web Audio decoding for rendering, `<audio>` playback, chat thread with Echo-Before-Cut cards, and Two-Track Sync UI | `index.html` |
| **API (`app/api/`)** | Multipart file validation, temp upload cleanup, REST endpoints, OpenAPI docs (`/docs`), and `/health` check | `audio_routes.py`, `sync_routes.py`, `chat_routes.py` |
| **Services (`app/services/`)** | Request orchestration bridging audio ingestion, beat tracking, rendering, and session state | `audio_service.py`, `sync_service.py`, `chat_edit_service.py` |
| **Analysis & Trackers (`app/analysis/`)** | Format loading (`soundfile`/`audioread`), mono/normalization preprocessing, `BaseBeatTracker` factory (`beat_this`, `librosa`), variable-tempo `BeatGrid` builder, click track generator | `audio_loader.py`, `preprocessing.py`, `grid_builder.py`, `click_export.py`, `trackers/` |
| **Two-Track Sync (`app/analysis/sync/`)** | Computes `tempo_a / tempo_b`, aligns anchor downbeats, evaluates beat error metrics (MAE/median/max), and renders a pitch-preserved mixed WAV (`librosa.effects.time_stretch`) | `engine.py`, `renderer.py` |
| **EDL & Agent (`app/agent/`, `app/analysis/edl/`)** | Maps natural language to typed EDL operations via Gemini/OpenAI function calling (with automatic offline rule-parser fallback and subjective pushback), performs zero-crossing micro-crossfade splices, warps the beat grid deterministically, and manages undo/redo snapshots | `llm_agent.py`, `tools.py`, `interpreter.py`, `splice_engine.py`, `grid_transformer.py`, `session_manager.py` |
| **Schemas (`app/schemas/`)** | Strict Pydantic v2 contracts for `BeatGrid`, `SyncResult`, `TypedEditOperation`, `EchoStatement`, and `ChatEditResponse` | `beat_grid.py`, `sync.py`, `edl.py` |

---

## Project Structure

```text
beat-agent/
├── app/
│   ├── main.py                      # FastAPI entrypoint, static mount, /health
│   ├── config.py                    # Pydantic-settings configuration (.env)
│   ├── agent/
│   │   ├── llm_agent.py             # Gemini / OpenAI function-calling agent
│   │   └── tools.py                 # Typed EDL tool schemas for LLM calls
│   ├── analysis/
│   │   ├── audio_loader.py          # WAV, MP3, FLAC loading & metadata probe
│   │   ├── preprocessing.py         # Mono conversion, normalization, silence checks
│   │   ├── grid_builder.py          # Local BPM, downbeat snapping, BeatGrid builder
│   │   ├── click_export.py          # 1.0 kHz beat / 1.5 kHz downbeat click track
│   │   ├── beat_tracker.py          # Backward-compatible tracker wrapper
│   │   ├── trackers/
│   │   │   ├── base.py              # BaseBeatTracker ABC & TrackerOutput
│   │   │   ├── factory.py           # Runtime tracker registry
│   │   │   ├── beat_this_tracker.py # Neural Beat This! (beats + genuine downbeats)
│   │   │   └── librosa_tracker.py   # Librosa baseline tracker
│   │   ├── sync/
│   │   │   ├── engine.py            # Tempo ratio, downbeat offset & error metrics
│   │   │   └── renderer.py          # Pitch-preserved Phase Vocoder stretch & mix
│   │   └── edl/
│   │       ├── interpreter.py       # LLM + rule-based parser & subjective pushback
│   │       ├── splice_engine.py     # Zero-crossing snap & equal-power crossfades
│   │       ├── grid_transformer.py  # Post-edit BeatGrid transformation
│   │       └── session_manager.py   # In-memory undo/redo session state
│   ├── api/                         # FastAPI route handlers (audio, sync, chat)
│   ├── schemas/                     # Pydantic v2 models
│   ├── services/                    # Service orchestration layer
│   └── static/
│       └── index.html               # Single-track Chat Editor + Two-Track Merge UI
├── evals/
│   ├── run_evals.py                 # mir_eval beat/downbeat accuracy harness
│   ├── run_sync_evals.py            # Two-track sync benchmark & CLI tool
│   ├── run_chat_evals.py            # Headless 5-session chat editing evaluation
│   └── README.md
├── tests/                           # Pytest unit & integration suite (111 tests)
├── Dockerfile                       # CPU PyTorch + pre-cached Beat This! image
├── docker-compose.yml               # Single-command container deployment
├── .dockerignore
├── .env.example
└── requirements.txt
```

---

## Environment Variables (`.env`)

Copy `.env.example` to `.env` (or pass environment variables directly in Docker). All settings are loaded by `app/config.py`:

| Variable | Default | Purpose |
|---|---|---|
| `DATA_DIR` | `data` | Root directory for temporary `uploads/`, rendered `outputs/`, `processed/`, and `sessions/`. |
| `MAX_UPLOAD_SIZE_MB` | `100` | Maximum allowed upload size in MB. |
| `ANALYSIS_SAMPLE_RATE` | `22050` | Target sample rate (Hz) used during analysis preprocessing. |
| `LOG_LEVEL` | `INFO` | Python logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `TRACKER_BACKEND` | `beat_this` | Default beat tracker (`beat_this` for neural beats + downbeats, or `librosa` for lightweight baseline). |
| `VARIABLE_TEMPO_THRESHOLD_BPM` | `3.5` | Local BPM standard deviation threshold above which a track is classified as `VARIABLE` tempo. |
| `LLM_PROVIDER` | `gemini` | LLM backend for chat editing (`gemini`, `openai`, or `ollama`). |
| `LLM_MODEL` | `gemini-1.5-flash` | Model name passed to the configured provider (e.g., `gemini-1.5-flash`, `gpt-4o-mini`). |
| `GEMINI_API_KEY` | *(empty)* | Google Gemini API key. If no LLM key is set, Beat Agent automatically runs in offline deterministic rule-parser mode. |
| `OPENAI_API_KEY` | *(empty)* | OpenAI-compatible API key. |
| `ANTHROPIC_API_KEY` | *(empty)* | Reserved in `Settings` (currently Gemini and OpenAI/Ollama tool-calling clients are wired in `llm_agent.py`). |
| `LLM_BASE_URL` | *(empty)* | Custom OpenAI-compatible base URL (e.g., `http://localhost:11434/v1` for Ollama). |

---

## Frontend Features

Visit **`http://127.0.0.1:8000/`** when running:

1. **Single Track Chat Editor**
   - Upload `WAV`, `MP3`, or `FLAC` and view BPM, time signature, `CONSTANT`/`VARIABLE` grid type, beat count, and duration.
   - Interactive waveform `<canvas>` with red bar downbeats (`Bar 1, 2...`), cyan beat ticks, and click-to-seek playhead.
   - Conversational beat/bar editing with **Echo Before Cut** confirmation, zero-click micro-crossfade splicing, subjective pushback, **Undo / Redo**, and **Download WAV / Export Grid JSON**.
2. **Two-Track Beat-Match & Merge (`#sync`)**
   - Upload **Master Track A** and **Slave Track B**, choose tracker (`beat_this` or `librosa`) and optional anchor bars.
   - Displays sync status, Track A/B BPM, stretch ratio, applied offset, beat MAE, downbeat error, matched beats, confidence, inline `<audio>` preview, and **Download Merged WAV**.

---

## Running Locally

```bash
python -m venv venv
.\venv\Scripts\activate          # Windows (or: source venv/bin/activate)
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- **Frontend UI**: `http://127.0.0.1:8000/` (or `http://127.0.0.1:8000/#sync` for Two-Track Merge)
- **Swagger Docs**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/health`

---

## Docker Deployment

The included `Dockerfile` uses CPU-only PyTorch wheels, installs `ffmpeg` and `libsndfile1`, pre-caches the `Beat This!` (`final0`) checkpoint at build time, runs as a non-root user, and uses `--workers 1` so in-memory chat editing sessions stay consistent across requests.

```bash
# Using Docker Compose (recommended)
docker compose up --build -d

# Or directly with Docker
docker build -t beat-agent .
docker run -d -p 8000:8000 --env-file .env --name beat-agent beat-agent
```

---

## Running Evals & Tests

```bash
# 1. Headless 5-session Chat Editing Evaluation
python evals/run_chat_evals.py

# 2. Two-Track Sync Benchmark (synthetic battery or real audio pair)
python evals/run_sync_evals.py --synthetic-suite
python evals/run_sync_evals.py path/to/track_a.wav path/to/track_b.wav --tracker beat_this

# 3. Beat & Downbeat Evaluation (requires audio path and optional reference file)
python evals/run_evals.py path/to/audio.wav path/to/reference.txt --compare

# 4. Unit & Integration Test Suite (111 tests)
pytest tests/ -v
```
