import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

from app.agent.tools import EDL_TOOL_DEFINITIONS
from app.config import settings
from app.schemas.beat_grid import BeatGrid
from app.schemas.edl import (
    FadeOp,
    GainOp,
    InsertRangeOp,
    KeepOnlyRangeOp,
    RemoveRangeOp,
    RepeatRangeOp,
    TypedEditOperation,
)

logger = logging.getLogger(__name__)


def build_system_prompt(grid: BeatGrid) -> str:
    total_beats = len(grid.beats)
    last_bar = grid.beats[-1].bar_number if grid.beats else 1
    tempo_info = f"{grid.tempo:.1f} BPM ({grid.grid_type.value} tempo)"
    time_sig = f"{grid.time_signature.numerator}/{grid.time_signature.denominator}" if grid.time_signature else "4/4"

    return (
        "You are Beat Agent, a professional AI audio editing agent. "
        "The core rule: The LLM interprets; deterministic signal-processing code measures and executes. "
        "You must never guess raw timestamps in seconds. Always address edits in musical units: beats and bars. "
        f"Track Context: Duration={grid.duration:.2f}s, Tempo={tempo_info}, TimeSignature={time_sig}, "
        f"TotalBeats={total_beats}, TotalBars={last_bar}. "
        "Guidelines:\n"
        "1. Turn natural language editing instructions into the exact matching tool call.\n"
        "2. If the user gives an ambiguous, subjective, or impossible instruction (e.g. 'chop out the boring part', "
        "'make it sound cool', 'remove the chorus' without bar/beat positions), YOU MUST CALL THE 'pushback' TOOL.\n"
        "3. If the user says 'undo', call the 'undo' tool. If 'redo', call 'redo'.\n"
        "4. Always select the single most accurate tool for the user's intent."
    )


def map_tool_call_to_op(
    tool_name: str,
    args: Dict[str, Any],
) -> Tuple[Optional[TypedEditOperation], Optional[str], Optional[str]]:
    if tool_name == "undo":
        return None, None, "UNDO"
    if tool_name == "redo":
        return None, None, "REDO"
    if tool_name == "pushback":
        return None, args.get("reason", "Subjective or ambiguous request."), None

    if tool_name == "remove_range":
        return (
            RemoveRangeOp(
                start_beat=args.get("start_beat"),
                end_beat=args.get("end_beat"),
                start_bar=args.get("start_bar"),
                end_bar=args.get("end_bar"),
            ),
            None,
            None,
        )

    if tool_name == "keep_only_range":
        return (
            KeepOnlyRangeOp(
                start_beat=args.get("start_beat"),
                end_beat=args.get("end_beat"),
                start_bar=args.get("start_bar"),
                end_bar=args.get("end_bar"),
            ),
            None,
            None,
        )

    if tool_name == "repeat_range":
        return (
            RepeatRangeOp(
                start_beat=args.get("start_beat"),
                end_beat=args.get("end_beat"),
                start_bar=args.get("start_bar"),
                end_bar=args.get("end_bar"),
                times=int(args.get("times", 1)),
            ),
            None,
            None,
        )

    if tool_name == "insert_range":
        return (
            InsertRangeOp(
                source_start_beat=args.get("source_start_beat"),
                source_end_beat=args.get("source_end_beat"),
                source_start_bar=args.get("source_start_bar"),
                source_end_bar=args.get("source_end_bar"),
                target_beat=args.get("target_beat"),
                target_bar=args.get("target_bar"),
            ),
            None,
            None,
        )

    if tool_name == "fade":
        return (
            FadeOp(
                start_beat=args.get("start_beat"),
                end_beat=args.get("end_beat"),
                start_bar=args.get("start_bar"),
                end_bar=args.get("end_bar"),
                fade_type=args.get("fade_type", "out"),
            ),
            None,
            None,
        )

    if tool_name == "gain":
        return (
            GainOp(
                start_beat=args.get("start_beat"),
                end_beat=args.get("end_beat"),
                start_bar=args.get("start_bar"),
                end_bar=args.get("end_bar"),
                gain_db=float(args.get("gain_db", 0.0)),
            ),
            None,
            None,
        )

    return None, f"Unknown tool called: {tool_name}", None


def call_openai_agent(
    message: str,
    grid: BeatGrid,
    api_key: str,
    base_url: Optional[str] = None,
    model: str = "gpt-4o-mini",
) -> Tuple[Optional[TypedEditOperation], Optional[str], Optional[str]]:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    system_prompt = build_system_prompt(grid)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ],
        tools=EDL_TOOL_DEFINITIONS,
        tool_choice="auto",
    )

    choice = response.choices[0]
    if choice.message.tool_calls:
        tc = choice.message.tool_calls[0]
        tool_name = tc.function.name
        tool_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
        return map_tool_call_to_op(tool_name, tool_args)

    return None, choice.message.content, None


def call_gemini_agent(
    message: str,
    grid: BeatGrid,
    api_key: str,
    model: str = "gemini-1.5-flash",
) -> Tuple[Optional[TypedEditOperation], Optional[str], Optional[str]]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    system_prompt = build_system_prompt(grid)

    tools_payload = [
        types.Tool(function_declarations=[tool["function"] for tool in EDL_TOOL_DEFINITIONS])
    ]

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=tools_payload,
        temperature=0.0,
    )

    response = client.models.generate_content(
        model=model,
        contents=message,
        config=config,
    )

    candidates = response.candidates
    if candidates and candidates[0].content and candidates[0].content.parts:
        for part in candidates[0].content.parts:
            if part.function_call:
                fc = part.function_call
                tool_name = fc.name
                tool_args = dict(fc.args) if fc.args else {}
                return map_tool_call_to_op(tool_name, tool_args)

    text_resp = response.text or "No action taken."
    return None, text_resp, None


def interpret_with_llm_agent(
    message: str,
    grid: BeatGrid,
) -> Optional[Tuple[Optional[TypedEditOperation], Optional[str], Optional[str]]]:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None

    raw_gemini = settings.gemini_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    raw_openai = settings.openai_api_key or os.environ.get("OPENAI_API_KEY")

    gemini_key = raw_gemini.strip() if raw_gemini else ""
    openai_key = raw_openai.strip() if raw_openai else ""

    if not gemini_key and not openai_key:
        return None

    provider = settings.llm_provider.lower()

    try:
        if (provider == "gemini" and gemini_key) or (gemini_key and not openai_key):
            return call_gemini_agent(
                message=message,
                grid=grid,
                api_key=gemini_key,
                model=settings.llm_model or "gemini-1.5-flash",
            )
        elif (provider in ["openai", "ollama"] and openai_key) or openai_key:
            return call_openai_agent(
                message=message,
                grid=grid,
                api_key=openai_key,
                base_url=settings.llm_base_url,
                model=settings.llm_model if "gpt" in settings.llm_model else "gpt-4o-mini",
            )
    except Exception as exc:
        logger.warning("LLM API execution encountered error: %s. Falling back to rule parser.", str(exc))
        return None

    return None
