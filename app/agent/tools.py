from typing import Any, Dict, List

EDL_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "remove_range",
            "description": "Remove or delete a slice of audio defined by beat numbers or bar numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_beat": {"type": "integer", "description": "1-based starting beat number."},
                    "end_beat": {"type": "integer", "description": "1-based ending beat number."},
                    "start_bar": {"type": "integer", "description": "1-based starting bar number."},
                    "end_bar": {"type": "integer", "description": "1-based ending bar number."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "keep_only_range",
            "description": "Keep only a specified range of beats or bars, trimming all other audio.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_beat": {"type": "integer", "description": "1-based starting beat number."},
                    "end_beat": {"type": "integer", "description": "1-based ending beat number."},
                    "start_bar": {"type": "integer", "description": "1-based starting bar number."},
                    "end_bar": {"type": "integer", "description": "1-based ending bar number."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "repeat_range",
            "description": "Repeat or loop a range of beats or bars a given number of additional times.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_beat": {"type": "integer", "description": "1-based starting beat number."},
                    "end_beat": {"type": "integer", "description": "1-based ending beat number."},
                    "start_bar": {"type": "integer", "description": "1-based starting bar number."},
                    "end_bar": {"type": "integer", "description": "1-based ending bar number."},
                    "times": {"type": "integer", "description": "Number of times to repeat the slice."},
                },
                "required": ["times"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "insert_range",
            "description": "Copy a source range of beats or bars and insert it at a target beat or bar position.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_start_beat": {"type": "integer"},
                    "source_end_beat": {"type": "integer"},
                    "source_start_bar": {"type": "integer"},
                    "source_end_bar": {"type": "integer"},
                    "target_beat": {"type": "integer"},
                    "target_bar": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fade",
            "description": "Apply a volume fade in or fade out over a range of beats or bars.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_beat": {"type": "integer"},
                    "end_beat": {"type": "integer"},
                    "start_bar": {"type": "integer"},
                    "end_bar": {"type": "integer"},
                    "fade_type": {"type": "string", "enum": ["in", "out"]},
                },
                "required": ["fade_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gain",
            "description": "Adjust the gain/volume in decibels over a specified range of beats or bars.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_beat": {"type": "integer"},
                    "end_beat": {"type": "integer"},
                    "start_bar": {"type": "integer"},
                    "end_bar": {"type": "integer"},
                    "gain_db": {"type": "number", "description": "Gain change in decibels (e.g. +3.0 or -6.0)."},
                },
                "required": ["gain_db"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "undo",
            "description": "Undo the previous edit operation in the active session.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "redo",
            "description": "Redo the previously undone edit operation in the active session.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pushback",
            "description": "Call this whenever the user request is ambiguous, subjective ('boring part', 'good part'), impossible, or lacks musical boundaries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Clear explanation of why the command cannot be deterministically executed and what musical parameters are needed.",
                    }
                },
                "required": ["reason"],
            },
        },
    },
]
