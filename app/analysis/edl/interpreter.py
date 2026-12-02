import re
from typing import Optional, Tuple, Union

from app.agent.llm_agent import interpret_with_llm_agent
from app.analysis.edl.grid_transformer import resolve_musical_bounds
from app.schemas.beat_grid import BeatGrid
from app.schemas.edl import (
    EchoStatement,
    EditOpType,
    FadeOp,
    GainOp,
    InsertRangeOp,
    KeepOnlyRangeOp,
    RemoveRangeOp,
    RepeatRangeOp,
    TypedEditOperation,
)

SUBJECTIVE_KEYWORDS = [
    "boring",
    "bad",
    "good",
    "best",
    "worst",
    "cool",
    "weird",
    "quiet part",
    "loud part",
    "chorus",
    "verse",
    "drop",
    "intro",
    "outro",
]

NUMBER_WORDS = {
    "one": 1,
    "once": 1,
    "two": 2,
    "twice": 2,
    "three": 3,
    "thrice": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "sixteen": 16,
    "thirty-two": 32,
}


def parse_number(text: str) -> Optional[int]:
    clean = text.lower().strip()
    if clean.isdigit():
        return int(clean)
    return NUMBER_WORDS.get(clean)


def check_for_subjective_intent(message: str) -> Optional[str]:
    lowered = message.lower()
    for word in SUBJECTIVE_KEYWORDS:
        if word in lowered:
            return (
                f"Cannot identify '{word}' deterministically without explicit musical boundaries. "
                "Please specify exact beats or bar numbers (for example: 'remove bar 5 to 8' or 'cut beat 1-32')."
            )
    return None


def parse_natural_language_command(
    message: str,
    grid: BeatGrid,
) -> Tuple[Optional[TypedEditOperation], Optional[str], Optional[str]]:
    llm_res = interpret_with_llm_agent(message, grid)
    if llm_res is not None:
        return llm_res

    text = message.strip()
    lowered = text.lower()
    clean_lower = lowered.rstrip(".!?,")

    if clean_lower in ["undo", "undo edit", "revert"]:
        return None, None, "UNDO"

    if clean_lower in ["redo", "redo edit"]:
        return None, None, "REDO"

    subjective_error = check_for_subjective_intent(lowered)
    if subjective_error:
        return None, subjective_error, None

    if "tempo change" in lowered:
        tempo_changes = [tc for tc in grid.local_tempos]
        if not tempo_changes:
            return None, "No tempo change detected in this track to reference.", None
        first_tc = tempo_changes[0]
        ref_beat = first_tc.beat_index
        matching_beats = [b for b in grid.beats if b.beat_index == ref_beat]
        if matching_beats:
            bar_before = max(1, (matching_beats[0].bar_number or 1) - 1)
        else:
            bar_before = 1

        times = 1
        repeat_match = re.search(r"(?:twice|two times|2 times|repeat.*?(\d+|twice|two))", lowered)
        if repeat_match:
            val = repeat_match.group(1) if repeat_match.groups() and repeat_match.group(1) else "twice"
            times = parse_number(val) or 2

        op = RepeatRangeOp(start_bar=bar_before, end_bar=bar_before, times=times)
        return op, None, None

    fade_match = re.search(
        r"fade\s*(out|in)\s*(?:the\s*)?(?:last|first)?\s*(\d+|one|two|four|eight|sixteen)?\s*(beats|bars)?",
        lowered,
    )
    if fade_match:
        fade_type = fade_match.group(1)
        count_str = fade_match.group(2)
        unit = fade_match.group(3) or "beats"
        count = parse_number(count_str) if count_str else 4

        if "last" in lowered or fade_type == "out":
            if unit == "bars":
                last_bar = (grid.beats[-1].bar_number or 1) if grid.beats else 1
                start_bar = max(1, last_bar - count + 1)
                return FadeOp(start_bar=start_bar, end_bar=last_bar, fade_type="out"), None, None
            else:
                total_beats = len(grid.beats)
                start_b = max(1, total_beats - count + 1)
                return FadeOp(start_beat=start_b, end_beat=total_beats, fade_type="out"), None, None
        else:
            if unit == "bars":
                return FadeOp(start_bar=1, end_bar=count, fade_type="in"), None, None
            else:
                return FadeOp(start_beat=1, end_beat=count, fade_type="in"), None, None

    loop_match = re.search(
        r"(?:loop|repeat)\s*(?:the\s*)?(?:first\s*)?(\d+|one|two|four|eight)?\s*(bars|beats)\s*(\d+|one|two|four|twice)?\s*(?:times)?",
        lowered,
    )
    if loop_match and ("loop" in lowered or "repeat" in lowered):
        num_units_str = loop_match.group(1)
        unit = loop_match.group(2)
        num_times_str = loop_match.group(3)

        num_units = parse_number(num_units_str) if num_units_str else 4
        num_times = parse_number(num_times_str) if num_times_str else 1

        if unit == "bars":
            return RepeatRangeOp(start_bar=1, end_bar=num_units, times=num_times), None, None
        else:
            return RepeatRangeOp(start_beat=1, end_beat=num_units, times=num_times), None, None

    cut_repeat_match = re.search(
        r"(?:cut|take|copy)\s*beat\s*(\d+)\s*(?:-|to)\s*(\d+)\s*and\s*repeat\s*(?:it\s*)?(\d+|twice|two times|thrice)?",
        lowered,
    )
    if cut_repeat_match:
        b_start = int(cut_repeat_match.group(1))
        b_end = int(cut_repeat_match.group(2))
        times_str = cut_repeat_match.group(3) or "twice"
        times = parse_number(times_str) or 1
        return RepeatRangeOp(start_beat=b_start, end_beat=b_end, times=times), None, None

    bar_range_del = re.search(
        r"(?:remove|delete|cut|chop)\s*(?:bars?)\s*(\d+)\s*(?:-|to)\s*(?:bars?\s*)?(\d+)",
        lowered,
    )
    if bar_range_del:
        bar_start = int(bar_range_del.group(1))
        bar_end = int(bar_range_del.group(2))
        return RemoveRangeOp(start_bar=bar_start, end_bar=bar_end), None, None

    single_bar_del = re.search(
        r"(?:remove|delete|cut|drop|chop)\s*(?:bar)\s*(\d+)",
        lowered,
    )
    if single_bar_del:
        bar_num = int(single_bar_del.group(1))
        return RemoveRangeOp(start_bar=bar_num, end_bar=bar_num), None, None

    beat_range_del = re.search(
        r"(?:remove|delete|cut|chop)\s*beats?\s*(\d+)\s*(?:-|to)\s*(?:beats?\s*)?(\d+)",
        lowered,
    )
    if beat_range_del:
        b_start = int(beat_range_del.group(1))
        b_end = int(beat_range_del.group(2))
        return RemoveRangeOp(start_beat=b_start, end_beat=b_end), None, None

    keep_match = re.search(
        r"(?:keep only|isolate|solo)\s*(?:beats?|bars?)?\s*(\d+)\s*(?:-|to)\s*(\d+)\s*(beats|bars)?",
        lowered,
    )
    if keep_match:
        val1 = int(keep_match.group(1))
        val2 = int(keep_match.group(2))
        unit = keep_match.group(3) or "bars"
        if unit == "bars":
            return KeepOnlyRangeOp(start_bar=val1, end_bar=val2), None, None
        return KeepOnlyRangeOp(start_beat=val1, end_beat=val2), None, None

    gain_match = re.search(
        r"(?:gain|boost|attenuate|volume)\s*([+-]?\d+(?:\.\d+)?)\s*(?:db)?\s*(?:on|for)?\s*(?:bar|beat)?\s*(\d+)?",
        lowered,
    )
    if gain_match:
        db_val = float(gain_match.group(1))
        bar_idx = int(gain_match.group(2)) if gain_match.group(2) else 1
        return GainOp(start_bar=bar_idx, end_bar=bar_idx, gain_db=db_val), None, None

    return (
        None,
        f"Could not parse musical instruction from '{text}'. Please provide an instruction using beats or bars (e.g. 'cut beat 1-32 and repeat it twice', 'fade out last 8 beats', 'remove bar 5').",
        None,
    )


def generate_echo_statement(
    op: TypedEditOperation,
    grid: BeatGrid,
) -> EchoStatement:
    if isinstance(op, RemoveRangeOp):
        s_sec, e_sec, s_beat, e_beat, s_bar, e_bar = resolve_musical_bounds(
            grid,
            start_beat=op.start_beat,
            end_beat=op.end_beat,
            start_bar=op.start_bar,
            end_bar=op.end_bar,
        )
        duration = round(e_sec - s_sec, 3)
        return EchoStatement(
            action="Remove range",
            target_description=f"Beats {s_beat}–{e_beat} (Bars {s_bar}–{e_bar})",
            start_beat=s_beat,
            end_beat=e_beat,
            start_bar=s_bar,
            end_bar=e_bar,
            start_time_seconds=round(s_sec, 3),
            end_time_seconds=round(e_sec, 3),
            duration_seconds=duration,
            summary=f"Removing beats {s_beat}–{e_beat} (bars {s_bar}–{e_bar}, {s_sec:.2f}s–{e_sec:.2f}s, duration {duration:.2f}s) from the audio.",
        )

    elif isinstance(op, KeepOnlyRangeOp):
        s_sec, e_sec, s_beat, e_beat, s_bar, e_bar = resolve_musical_bounds(
            grid,
            start_beat=op.start_beat,
            end_beat=op.end_beat,
            start_bar=op.start_bar,
            end_bar=op.end_bar,
        )
        duration = round(e_sec - s_sec, 3)
        return EchoStatement(
            action="Keep only range",
            target_description=f"Beats {s_beat}–{e_beat} (Bars {s_bar}–{e_bar})",
            start_beat=s_beat,
            end_beat=e_beat,
            start_bar=s_bar,
            end_bar=e_bar,
            start_time_seconds=round(s_sec, 3),
            end_time_seconds=round(e_sec, 3),
            duration_seconds=duration,
            summary=f"Keeping only beats {s_beat}–{e_beat} (bars {s_bar}–{e_bar}, {s_sec:.2f}s–{e_sec:.2f}s) and trimming all other audio.",
        )

    elif isinstance(op, RepeatRangeOp):
        s_sec, e_sec, s_beat, e_beat, s_bar, e_bar = resolve_musical_bounds(
            grid,
            start_beat=op.start_beat,
            end_beat=op.end_beat,
            start_bar=op.start_bar,
            end_bar=op.end_bar,
        )
        duration = round(e_sec - s_sec, 3)
        return EchoStatement(
            action=f"Repeat range {op.times} time(s)",
            target_description=f"Beats {s_beat}–{e_beat} (Bars {s_bar}–{e_bar})",
            start_beat=s_beat,
            end_beat=e_beat,
            start_bar=s_bar,
            end_bar=e_bar,
            start_time_seconds=round(s_sec, 3),
            end_time_seconds=round(e_sec, 3),
            duration_seconds=duration,
            summary=f"Repeating beats {s_beat}–{e_beat} (bars {s_bar}–{e_bar}, {s_sec:.2f}s–{e_sec:.2f}s, length {duration:.2f}s) {op.times} additional time(s).",
        )

    elif isinstance(op, FadeOp):
        s_sec, e_sec, s_beat, e_beat, s_bar, e_bar = resolve_musical_bounds(
            grid,
            start_beat=op.start_beat,
            end_beat=op.end_beat,
            start_bar=op.start_bar,
            end_bar=op.end_bar,
        )
        duration = round(e_sec - s_sec, 3)
        return EchoStatement(
            action=f"Fade {op.fade_type}",
            target_description=f"Beats {s_beat}–{e_beat} (Bars {s_bar}–{e_bar})",
            start_beat=s_beat,
            end_beat=e_beat,
            start_bar=s_bar,
            end_bar=e_bar,
            start_time_seconds=round(s_sec, 3),
            end_time_seconds=round(e_sec, 3),
            duration_seconds=duration,
            summary=f"Applying fade {op.fade_type} on beats {s_beat}–{e_beat} (bars {s_bar}–{e_bar}, {s_sec:.2f}s–{e_sec:.2f}s, length {duration:.2f}s).",
        )

    elif isinstance(op, GainOp):
        s_sec, e_sec, s_beat, e_beat, s_bar, e_bar = resolve_musical_bounds(
            grid,
            start_beat=op.start_beat,
            end_beat=op.end_beat,
            start_bar=op.start_bar,
            end_bar=op.end_bar,
        )
        duration = round(e_sec - s_sec, 3)
        return EchoStatement(
            action=f"Apply gain ({op.gain_db:+.1f} dB)",
            target_description=f"Beats {s_beat}–{e_beat} (Bars {s_bar}–{e_bar})",
            start_beat=s_beat,
            end_beat=e_beat,
            start_bar=s_bar,
            end_bar=e_bar,
            start_time_seconds=round(s_sec, 3),
            end_time_seconds=round(e_sec, 3),
            duration_seconds=duration,
            summary=f"Applying {op.gain_db:+.1f} dB gain to beats {s_beat}–{e_beat} (bars {s_bar}–{e_bar}, {s_sec:.2f}s–{e_sec:.2f}s).",
        )

    elif isinstance(op, InsertRangeOp):
        s_sec, e_sec, s_beat, e_beat, s_bar, e_bar = resolve_musical_bounds(
            grid,
            start_beat=op.source_start_beat,
            end_beat=op.source_end_beat,
            start_bar=op.source_start_bar,
            end_bar=op.source_end_bar,
        )
        t_sec, _, t_beat, _, t_bar, _ = resolve_musical_bounds(
            grid,
            start_beat=op.target_beat,
            start_bar=op.target_bar,
        )
        duration = round(e_sec - s_sec, 3)
        return EchoStatement(
            action="Insert range",
            target_description=f"Beats {s_beat}–{e_beat} into Beat {t_beat}",
            start_beat=s_beat,
            end_beat=e_beat,
            start_bar=s_bar,
            end_bar=e_bar,
            start_time_seconds=round(s_sec, 3),
            end_time_seconds=round(e_sec, 3),
            duration_seconds=duration,
            summary=f"Inserting beats {s_beat}–{e_beat} (duration {duration:.2f}s) at beat {t_beat} ({t_sec:.2f}s).",
        )

    raise ValueError(f"Unknown operation: {op}")
