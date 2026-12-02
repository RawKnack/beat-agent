# Evaluation & Benchmark Harness

The evaluation harness measures beat and downbeat tracking accuracy using `mir_eval`.

## Metrics Computed

- **Beat F-measure, Precision, Recall** at ±70 ms (MIREX standard)
- **Beat F-measure, Precision, Recall** at ±20 ms (Strict target from assignment PDF: $\ge 0.90$)
- **Downbeat F-measure, Precision, Recall** at ±70 ms and ±20 ms (Strict target: $\ge 0.80$)

## Usage

```bash
# Evaluate using default Beat This! tracker
python evals/run_evals.py path/to/audio.wav [path/to/reference.txt]

# Evaluate specific tracker
python evals/run_evals.py path/to/audio.wav path/to/reference.txt --tracker librosa
python evals/run_evals.py path/to/audio.wav path/to/reference.txt --tracker beat_this

# Compare Librosa baseline and Beat This! side-by-side
python evals/run_evals.py path/to/audio.wav path/to/reference.txt --compare
```

## Annotation File Format

Reference files can be plain text:
1. One column: `<timestamp_seconds>` (beats only)
2. Two columns: `<timestamp_seconds> <beat_number>` (where `1` indicates downbeat)
